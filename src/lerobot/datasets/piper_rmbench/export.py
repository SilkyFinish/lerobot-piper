"""Create a relocatable Piper dataset without embedding host paths."""

import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .portable.piper_contract import (
    CONTRACT,
    FIELDS,
    RGB,
    check_series,
    piper_to_rmbench,
    sha256,
    statistics,
    validate,
    verify_files,
    write_json,
)
from .reader import PiperReader


def write_episode(root, source, episode):
    i = episode["episode_index"]
    state, action, times, text = source.read(episode)
    name = f"episode{i:06d}"
    path = root / "data" / (name + ".hdf5")
    path.parent.mkdir(exist_ok=True)
    arrays = {"observation.state": piper_to_rmbench(state), "action": piper_to_rmbench(action)}
    with h5py.File(path, "x") as f:
        f["data_format_version"] = source.export_version
        f.attrs["gripper_unit"] = source.gripper_unit
        for group, key in (("state", "observation.state"), ("action", "action")):
            for field, sl in FIELDS.items():
                f[f"{group}/{field}"] = arrays[key][:, sl]
        f["additional_info/fps"] = source.fps
        f["additional_info/timestamp"] = times
        f["additional_info/frame_index"] = np.arange(len(times))
        f["additional_info/source_episode"] = i
        pictures = f.create_dataset(
            RGB,
            shape=(len(times), 240, 320, 3),
            dtype="u1",
            chunks=(1, 240, 320, 3),
            compression="lzf",
            fletcher32=True,
        )
        for t, image in enumerate(source.images(episode, times)):
            pictures[t] = image
    write_json(root / "instruction" / (name + ".json"), {"seen": [text]})
    return {
        "source_episode": i,
        "frames": len(times),
        "instruction": text,
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256(path),
        "rgb_shapes": {"cam_head": [240, 320, 3]},
        "data_format_version": source.export_version,
        "next_state_action_max_error": check_series(state, action, times, source.fps, source.gripper_unit),
    }, arrays


def write_metadata(root, info, rows, arrays, splits, pts_error):
    tasks = json.dumps({"task_index": 0, "task": info["instruction"]}, ensure_ascii=False) + "\n"
    stats_path = "prepared/train/dataset_stats.json"
    stats = statistics(arrays, splits["train"], info["fps"], info["source_robot"], info["gripper_unit"])
    write_json(root / stats_path, stats)
    write_json(root / "meta/split.json", splits)
    write_json(root / "meta/dataset_info.json", info)
    (root / "meta/tasks.jsonl").write_text(tasks, encoding="utf-8")
    (root / "meta/episodes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    codec_path = "tools/decode_image_bit.py"
    for split, ids in splits.items():
        if not ids:
            continue
        target = root / "prepared" / split
        write_json(
            target / "manifest.template.json",
            {
                "action_contract": CONTRACT,
                "gripper_unit": info["gripper_unit"],
                "task": info["task"],
                "split": split,
                "seed": info["seed"],
                "codec_path": codec_path,
                "codec_sha256": sha256(root / codec_path),
                "statistics": stats_path,
                "episodes": [rows[i] for i in ids],
            },
        )
        (target / "meta").mkdir()
        (target / "meta/tasks.jsonl").write_text(tasks, encoding="utf-8")
    warnings = []
    for key, summary in stats["stats"].items():
        for j in info["active_indices"]:
            if summary["q99"][j] - summary["q01"][j] < 1e-4:
                warnings.append(f"{key} active channel {j} has degenerate q01/q99; check demonstrations")
    train_frames = sum(rows[i]["frames"] for i in splits["train"])
    write_json(
        root / "conversion_report.json",
        {
            **info,
            "train_frames": train_frames,
            "validation_frames": info["frames"] - train_frames,
            "max_video_pts_error_s": pts_error,
            "max_alignment_error": max(r["next_state_action_max_error"] for r in rows),
            "train_max_history_blocks": max(
                math.ceil((rows[i]["frames"] - 1) / 4) + 1 for i in splits["train"]
            ),
            "logical_and_packed_tensor_bytes": train_frames * (196 + 784) * 1024 * 4 * 2,
            "warnings": warnings,
        },
    )
    for warning in warnings:
        print("WARNING:", warning)


def convert(source_dir, output, task_name, camera="primary", train_ratio=0.9, seed=7):
    if not task_name.strip() or not 0 < train_ratio <= 1:
        raise ValueError("Use a non-empty task name and 0 < train_ratio <= 1")
    source = PiperReader(Path(source_dir), camera)
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(source.root):
        raise ValueError("Use a fresh export directory outside the source recording")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = len(source.episodes)
    val_size = 0 if train_ratio == 1 else min(count - 1, max(1, round(count * (1 - train_ratio))))
    validation = set(np.random.default_rng(seed).permutation(count)[:val_size].tolist())
    splits = {"train": sorted(set(range(count)) - validation), "val": sorted(validation)}
    with TemporaryDirectory(prefix=".piper-export-", dir=output.parent) as temp:
        root = Path(temp) / "export"
        root.mkdir()
        rows, arrays = [], {}
        for i, episode in enumerate(source.episodes):
            try:
                row, values = write_episode(root, source, episode)
            except Exception as exc:
                raise ValueError(f"Episode {i}: {exc}") from exc
            if rows and row["instruction"] != rows[0]["instruction"]:
                raise ValueError("v4_moe single-task export requires one fixed instruction")
            rows.append(row)
            if i not in validation:
                arrays[i] = values
            print(f"Episode {i + 1}/{count}: {row['frames']} frames", flush=True)
        tool_dir = root / "tools"
        original = Path(__file__).parent / "portable"
        tool_dir.mkdir()
        for name in ("decode_image_bit.py", "piper_contract.py", "resolve_paths.py"):
            shutil.copyfile(original / name, tool_dir / name)
        info = {
            "format": source.export_version,
            "gripper_unit": source.gripper_unit,
            "task": task_name,
            "instruction": rows[0]["instruction"],
            "episodes": count,
            "frames": sum(r["frames"] for r in rows),
            "fps": source.fps,
            "source_camera": source.image,
            "rgb": "cam_head uint8 RGB 320x240 INTER_AREA",
            "source_robot": source.robot_type,
            "timestamp_basis": "LeRobot frame_index/fps",
            "active_indices": list(range(len(source.motor_names))),
            "zero_indices": list(range(len(source.motor_names), 14)),
            "seed": seed,
            "train_ratio": train_ratio,
        }
        write_metadata(root, info, rows, arrays, splits, source.max_video_error)
        layout = (
            "Both arms are recorded. Slots 0..6 are left, slots 7..13 are right. "
            if source.robot_type == "bi_piper"
            else "Piper occupies slots 0..6, right slots are zero and still contribute to training loss. "
        )
        (root / "README.md").write_text(
            "# Piper head-camera dataset\n\n"
            "Run sha256sum -c checksums.sha256 in the extracted directory. "
            "Run python tools/resolve_paths.py --output /path/to/new_manifest_folder to bind absolute paths. "
            "Put caches and training runs outside this directory. "
            "In the model repository use a single cam_head and train/meta/tasks.jsonl. "
            f"Gripper unit: {source.gripper_unit}. "
            f"{layout}Actions already target the next observed joint state. Do not shift again.\n",
            encoding="utf-8",
        )
        with (root / "checksums.sha256").open("w", encoding="utf-8", newline="\n") as checks:
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.name != "checksums.sha256":
                    checks.write(f"{sha256(path)}  {path.relative_to(root).as_posix()}\n")
        validate(root)
        root.rename(output)
    return info


def package(dataset, output):
    root, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(root) or not output.name.endswith(".tar.zst"):
        raise ValueError("Use a fresh .tar.zst path outside the dataset")
    files = verify_files(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        archive = Path(temp) / "dataset.tar.zst"
        names = [f"{root.name}/{name}" for name in [*files, "checksums.sha256"]]
        subprocess.run(
            ["tar", "--zstd", "-cf", str(archive), "--null", "-T", "-"],
            input=("\0".join(names) + "\0").encode(),
            cwd=root.parent,
            check=True,
        )
        subprocess.run(["zstd", "-qt", str(archive)], check=True)
        archive.rename(output)
    print(sha256(output), output.name)
