"""Shared export/receiver validation. Requires no installed LeRobot package."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

MOTOR_NAMES = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos"]
DUAL_MOTOR_NAMES = [f"{side}_{name}" for side in ("left", "right") for name in MOTOR_NAMES]
MOTOR_LAYOUTS = {"piper": MOTOR_NAMES, "bi_piper": DUAL_MOTOR_NAMES}
FIELDS = {
    "left_arm_joint_states": slice(0, 6),
    "left_ee_joint_states": slice(6, 7),
    "right_arm_joint_states": slice(7, 13),
    "right_ee_joint_states": slice(13, 14),
}
CONTRACT = "aloha_absolute_joint_14"
VERSION = "piper_head_v1"
MM_VERSION = "piper_head_v2"
MAX_GRIPPER_MM = 85.0


def format_version(unit):
    if unit not in ("binary", "mm"):
        raise ValueError(f"Unknown gripper unit: {unit}")
    return MM_VERSION if unit == "mm" else VERSION


RGB = "vision/cam_head/colors"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_series(state, action, times, fps, gripper_unit="binary"):
    n = len(state)
    if n < 2 or state.shape not in ((n, 7), (n, 14)) or action.shape != state.shape:
        raise ValueError("Expected at least two Piper rows of shape [T,7] or [T,14]")
    if times.shape != (n,) or not np.allclose(times, np.arange(n) / fps, rtol=0, atol=1e-4):
        raise ValueError("Expected LeRobot timestamps frame_index / fps")
    format_version(gripper_unit)
    for array in (state, action):
        if not np.isfinite(array).all():
            raise ValueError("Non-finite joint or gripper value")
        grips = array[:, 6::7]
        if gripper_unit == "mm":
            if np.any((grips < 0) | (grips > MAX_GRIPPER_MM)):
                raise ValueError("Gripper feedback outside 0–85 mm")
        elif not np.isin(grips, [0, 1]).all():
            raise ValueError("Expected binary Piper gripper")
    error = float(np.abs(action[:-1] - state[1:]).max())
    if error > 1e-6:
        raise ValueError(f"Expected external recording action[t] = state[t+1], error={error:g}")
    return error


def piper_to_rmbench(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] not in (7, 14) or not np.isfinite(values).all():
        raise ValueError("Expected finite [T,7] or [T,14] Piper vectors")
    return values if values.shape[1] == 14 else np.pad(values, ((0, 0), (0, 7)))


def rmbench_to_piper(values, *, robot_type="piper"):
    """Use on denormalized predictions only."""
    values = np.asarray(values)
    if values.shape[-1:] != (14,) or not np.isfinite(values).all():
        raise ValueError("Expected finite [...,14] predictions")
    if robot_type not in MOTOR_LAYOUTS:
        raise ValueError(f"Unknown Piper type: {robot_type}")
    return values[..., : len(MOTOR_LAYOUTS[robot_type])].copy()


def vectors(handle, group):
    return np.concatenate([handle[f"{group}/{field}"][:] for field in FIELDS], axis=1)


def statistics(arrays, train_ids, fps, robot_type="piper", gripper_unit="binary"):
    names = MOTOR_LAYOUTS[robot_type]
    stats = {}
    for key in ("observation.state", "action"):
        x = np.concatenate([arrays[i][key] for i in train_ids])
        # Parquet column selection and HDF5 readback can differ in memory order.
        # Accumulate in float64 so long float32 trajectories validate across both layouts.
        stats[key] = {
            "mean": x.mean(0, dtype=np.float64).tolist(),
            "std": x.std(0, dtype=np.float64).tolist(),
            "count": [len(x)],
            "min": x.min(0).tolist(),
            "max": x.max(0).tolist(),
            "q01": np.quantile(x, 0.01, axis=0).tolist(),
            "q99": np.quantile(x, 0.99, axis=0).tolist(),
        }
    return {
        "version": 1,
        "features": {
            "action": {"type": "ACTION", "shape": [14]},
            "observation.state": {"type": "STATE", "shape": [14]},
        },
        "normalization": {"action": "QUANTILE", "state": "QUANTILE", "clip_values": False},
        "stats": stats,
        "metadata": {
            "benchmark": format_version(gripper_unit),
            "action_contract": CONTRACT,
            "robot": robot_type,
            "statistics_source_episodes": train_ids,
            "joint_units": "radians",
            "active_arm": "both" if robot_type == "bi_piper" else "left",
            "active_indices": list(range(len(names))),
            "inactive_fill": None if robot_type == "bi_piper" else 0,
            "gripper_indices": [6, 13],
            **(
                {"gripper_range": [0, MAX_GRIPPER_MM], "gripper_unit": "mm"}
                if gripper_unit == "mm"
                else {"gripper_range": [0, 1], "gripper_open": 1}
            ),
            "camera_order": ["cam_head"],
            "fps": fps,
            "image_transform": "stretch224_rgb",
            "target_alignment": "action[t] = state[t+1]",
            "piper_order": names,
        },
    }


def verify_files(root):
    files = {}
    for line in (root / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        if (
            name in files
            or not path.is_file()
            or path.is_symlink()
            or path.resolve() != path
            or not path.is_relative_to(root)
            or sha256(path) != digest
        ):
            raise ValueError(f"Missing, unsafe or corrupt package entry: {name}")
        files[name] = digest
    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if actual != set(files) | {"checksums.sha256"}:
        raise ValueError("Unexpected or missing files. Store caches and outputs outside the package.")
    return files


def validate(root, *, decode=True):
    root = Path(root).resolve()
    files = verify_files(root)
    info = read_json(root / "meta/dataset_info.json")
    splits = read_json(root / "meta/split.json")
    ids = splits["train"] + splits["val"]
    unit = info.get("gripper_unit", "binary")
    version = format_version(unit)
    if info["format"] != version or not splits["train"] or sorted(ids) != list(range(info["episodes"])):
        raise ValueError("Invalid format, incomplete or overlapping splits")
    robot_type = info["source_robot"]
    if robot_type not in MOTOR_LAYOUTS:
        raise ValueError(f"Unknown Piper type: {robot_type}")
    width = len(MOTOR_LAYOUTS[robot_type])
    if info["active_indices"] != list(range(width)) or info["zero_indices"] != list(range(width, 14)):
        raise ValueError("Invalid arm layout")
    train = {}
    total = 0
    for split, indices in splits.items():
        if not indices:
            continue
        folder = root / "prepared" / split
        m = read_json(folder / "manifest.template.json")
        if (
            m["action_contract"] != CONTRACT
            or m.get("gripper_unit", "binary") != unit
            or m["split"] != split
            or m["task"] != info["task"]
            or m["codec_path"] != "tools/decode_image_bit.py"
            or files[m["codec_path"]] != m["codec_sha256"]
            or m["statistics"] != "prepared/train/dataset_stats.json"
            or [r["source_episode"] for r in m["episodes"]] != indices
        ):
            raise ValueError(f"Manifest mismatch: {split}")
        task = read_json(folder / "meta/tasks.jsonl")
        if task != {"task_index": 0, "task": info["instruction"]}:
            raise ValueError("Text prompt mismatch")
        for row in m["episodes"]:
            i = row["source_episode"]
            n = row["frames"]
            if (
                row["path"] != f"data/episode{i:06d}.hdf5"
                or files[row["path"]] != row["sha256"]
                or row["instruction"] != task["task"]
            ):
                raise ValueError(f"Invalid episode row: {i}")
            with h5py.File(root / row["path"], "r") as f:
                if (
                    f["data_format_version"].asstr()[()] != version
                    or f.attrs.get("gripper_unit", "binary") != unit
                    or f["additional_info/source_episode"][()] != i
                    or f["additional_info/fps"][()] != info["fps"]
                    or not np.array_equal(f["additional_info/frame_index"][:], np.arange(n))
                ):
                    raise ValueError(f"Metadata mismatch: {i}")
                for group in ("state", "action"):
                    for field, sl in FIELDS.items():
                        ds = f[f"{group}/{field}"]
                        if ds.shape != (n, sl.stop - sl.start) or ds.dtype != np.float32:
                            raise ValueError(f"Invalid {group}/{field} in episode {i}")
                state, action = vectors(f, "state"), vectors(f, "action")
                if state[:, width:].any() or action[:, width:].any():
                    raise ValueError(f"Nonzero padding: {i}")
                check_series(
                    state[:, :width], action[:, :width], f["additional_info/timestamp"][:], info["fps"], unit
                )
                images = f[RGB]
                if images.shape != (n, 240, 320, 3) or images.dtype != np.uint8:
                    raise ValueError(f"RGB shape mismatch: {i}")
                if decode:
                    for start in range(0, n, 32):
                        images[start : start + 32]  # Force chunk decompression and Fletcher32 validation.
                if split == "train":
                    train[i] = {"observation.state": state, "action": action}
                total += n
    expected = statistics(train, splits["train"], info["fps"], robot_type, unit)
    saved = read_json(root / "prepared/train/dataset_stats.json")
    for key, values in expected.pop("stats").items():
        for stat, value in values.items():
            if not np.allclose(saved["stats"][key][stat], value, rtol=1e-5, atol=1e-6):
                raise ValueError(f"Training statistics mismatch: {key}/{stat}")
    if any(saved.get(k) != v for k, v in expected.items()) or total != info["frames"]:
        raise ValueError("Dataset statistics or frame count mismatch")
    return info
