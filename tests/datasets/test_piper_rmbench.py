"""CPU-only integration fixtures with shared MP4 and Parquet shards."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot.datasets.piper_rmbench.export import convert, package
from lerobot.datasets.piper_rmbench.portable.piper_contract import (
    DUAL_MOTOR_NAMES,
    MOTOR_NAMES,
    RGB,
    read_json,
    rmbench_to_piper,
    statistics,
    validate,
    vectors,
    write_json,
)
from lerobot.datasets.piper_rmbench.preview import render, render_recording


def parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def recording(root, lengths=(8, 10, 9), defect=None, dual=False, mm=False):
    names = DUAL_MOTOR_NAMES if dual else MOTOR_NAMES
    key = "observation.images.primary"
    shard = "chunk-000/file-000"
    video = root / "videos" / key / (shard + ".mp4")
    video.parent.mkdir(parents=True)
    fmt = "chunk-{chunk_index:03d}/file-{file_index:03d}"
    fps = 30
    write_json(
        root / "meta/info.json",
        {
            "codebase_version": "v3.0",
            **({"piper_gripper_unit": "mm"} if mm else {}),
            "robot_type": "bi_piper" if dual else "piper",
            "fps": fps,
            "total_episodes": len(lengths),
            "total_frames": sum(lengths),
            "data_path": "data/" + fmt + ".parquet",
            "video_path": "videos/{video_key}/" + fmt + ".mp4",
            "features": {
                key: {"dtype": "video", "shape": [96, 128, 3]},
                "observation.state": {"names": names[::-1]},
                "action": {"names": names},
            },
        },
    )
    parquet(root / "meta/tasks.parquet", [{"task_index": 0, "task": "move the tape"}])
    episodes, rows = [], []
    with av.open(str(video), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 128, 96, "yuv420p"
        stream.gop_size = 6
        for ep, n in enumerate(lengths):
            first = len(rows)
            prefix = "videos/" + key
            episodes.append(
                {
                    "episode_index": ep,
                    "length": n,
                    "dataset_from_index": first,
                    "dataset_to_index": first + n,
                    "data/chunk_index": 0,
                    "data/file_index": 0,
                    prefix + "/chunk_index": 0,
                    prefix + "/file_index": 0,
                    prefix + "/from_timestamp": first / fps,
                    prefix + "/to_timestamp": (first + n) / fps,
                }
            )
            for i in range(n):
                q = [ep + j / 10 + i / 100 for j in range(6)] + [float(i % 2)]
                a = [ep + j / 10 + (i + 1) / 100 for j in range(6)] + [float((i + 1) % 2)]
                if dual:
                    q.extend([-x - 1 for x in q[:6]] + [1 - q[6]])
                    a.extend([-x - 1 for x in a[:6]] + [1 - a[6]])
                if mm:
                    q[6], q[13] = 69.37 - i * 2.75, 45.125 + i * 0.5
                    a[6], a[13] = 69.37 - (i + 1) * 2.75, 45.125 + (i + 1) * 0.5
                if ep == 0 and i == 0:
                    if defect == "right_alignment":
                        a[7] += 1
                    if defect == "right_gripper":
                        q[13] = 0.2
                    if defect == "alignment":
                        a[0] += 1
                    if defect == "nan":
                        a[2] = float("nan")
                    if defect == "gripper":
                        q[6] = 0.2
                rows.append(
                    {
                        "episode_index": ep,
                        "frame_index": i,
                        "index": len(rows),
                        "timestamp": i / fps,
                        "task_index": 0,
                        "observation.state": q[::-1],
                        "action": a,
                    }
                )
                if defect == "video" and ep == len(lengths) - 1 and i == n - 1:
                    continue
                rgb = np.full((96, 128, 3), [190 - ep * 70, 20 + i * 10, 27 + ep * 70], dtype=np.uint8)
                for pkt in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                    container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    parquet(root / "meta/episodes" / (shard + ".parquet"), episodes)
    parquet(root / "data" / (shard + ".parquet"), rows)
    return root


def test_long_trajectory_statistics_match_across_memory_layouts():
    # Gripper held open for most of a long episode. Float32 reductions drift in C order.
    values = np.zeros((2054, 14), dtype=np.float32)
    values[177:, 6] = 1
    values[:, 13] = 1
    p = 1877 / len(values)
    for order in ("C", "F"):
        x = values.copy(order=order)
        arrays = {0: {"observation.state": x, "action": x}}
        stats = statistics(arrays, [0], 30, "bi_piper")["stats"]
        for key in ("observation.state", "action"):
            assert stats[key]["mean"][6] == pytest.approx(p, abs=1e-12)
            assert stats[key]["std"][6] == pytest.approx(np.sqrt(p * (1 - p)), abs=1e-12)
            assert stats[key]["std"][13] == 0


def test_preview_saved_dual_episode_is_read_only(tmp_path):
    src = recording(tmp_path / "source", dual=True)
    before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    output = tmp_path / "preview.html"
    with pytest.raises(ValueError, match="outside"):
        render_recording(src, 1, src / "bad.html", expected_count=3)
    for episode, count in ((-1, 3), (3, 3), (1, 2)):
        with pytest.raises(ValueError):
            render_recording(src, episode, output, expected_count=count)
    render_recording(src, 1, output, expected_count=3)
    payload = output.read_text(encoding="utf-8").split("names,ep,fps}=", 1)[1].split(";", 1)[0]
    data = json.loads(payload)
    assert data["ep"] == 1 and len(data["names"]) == 14
    assert len(data["frames"]) == len(data["s"]) == len(data["a"]) == len(data["t"]) == 10
    assert data["s"][0][0] == pytest.approx(1.0)
    with pytest.raises(FileExistsError):
        render_recording(src, 2, output, expected_count=3)
    assert before == {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}


def test_conversion(tmp_path):
    src = recording(tmp_path / "source")
    dest = tmp_path / "package"
    convert(src, dest, "place_tape", seed=7)
    assert validate(dest)["frames"] == 27
    splits = read_json(dest / "meta/split.json")
    assert len(splits["val"]) == 1
    train = []
    for i, n in enumerate((8, 10, 9)):
        with h5py.File(dest / f"data/episode{i:06d}.hdf5", "r") as f:
            state, action = vectors(f, "state"), vectors(f, "action")
            assert state.shape == action.shape == (n, 14)
            assert list(f["vision"]) == ["cam_head"]
            assert f[RGB].shape == (n, 240, 320, 3)
            np.testing.assert_allclose(f[RGB][0, 20, 20], [190 - i * 70, 20, 27 + i * 70], atol=6)
            np.testing.assert_allclose(
                f[RGB][-1, 20, 20], [190 - i * 70, 20 + (n - 1) * 10, 27 + i * 70], atol=6
            )
            np.testing.assert_allclose(state[0, :6], np.arange(6) / 10 + i)
            np.testing.assert_array_equal(action[:-1], state[1:])
            assert rmbench_to_piper(action)[-1, 0] == pytest.approx(i + n / 100)
            assert not np.any(state[:, 7:]) and not np.any(action[:, 7:])
            if i in splits["train"]:
                train.append(action)
    stats = read_json(dest / "prepared/train/dataset_stats.json")
    np.testing.assert_allclose(
        stats["stats"]["action"]["q99"], np.quantile(np.concatenate(train), 0.99, axis=0)
    )
    render(dest, 1, tmp_path / "preview.html")
    assert "image/jpeg;base64" in (tmp_path / "preview.html").read_text()
    with pytest.raises(ValueError, match="fresh"):
        convert(src, dest, "place_tape")
    with (dest / "data/episode000000.hdf5").open("ab") as file:
        file.write(b"invalid")
    with pytest.raises(ValueError, match="corrupt"):
        validate(dest)


@pytest.mark.parametrize("defect", ["nan", "alignment", "gripper", "video"])
def test_bad_source_never_publishes(tmp_path, defect):
    src = recording(tmp_path / "source", defect=defect)
    with pytest.raises(ValueError, match="Episode"):
        convert(src, tmp_path / "failed", "test")
    assert not (tmp_path / "failed").exists()


def test_single_episode(tmp_path):
    convert(recording(tmp_path / "src", (4,)), tmp_path / "out", "test")
    assert read_json(tmp_path / "out/meta/split.json") == {"train": [0], "val": []}


@pytest.mark.skipif(not shutil.which("zstd"), reason="zstd required for .tar.zst")
@pytest.mark.parametrize("dual", [False, True])
def test_relocation(tmp_path, dual):
    root = tmp_path / "collection"
    convert(recording(tmp_path / "src", dual=dual), root, "test")
    archive = tmp_path / "dataset.tar.zst"
    package(root, archive)
    moved = tmp_path / "other server"
    moved.mkdir()
    subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(moved)], check=True)
    tool = moved / "collection/tools/resolve_paths.py"
    prepared = moved / "inputs"
    subprocess.run([sys.executable, str(tool), "--output", str(prepared)], check=True)
    for split in ("train", "val"):
        manifest = json.loads((prepared / split / "manifest.json").read_text())
        assert Path(manifest["statistics"]) == prepared / "train/dataset_stats.json"
        assert Path(manifest["codec_path"]).parent == tool.parent
        assert all(Path(row["path"]).is_relative_to(moved) for row in manifest["episodes"])
    assert not any("cache" in p.name for p in (moved / "collection").rglob("*") if p.name != "__pycache__")


def test_dual_conversion(tmp_path):
    dest = tmp_path / "package"
    convert(recording(tmp_path / "src", dual=True), dest, "pass_tape")
    info = validate(dest)
    assert info["source_robot"] == "bi_piper"
    assert info["active_indices"] == list(range(14)) and info["zero_indices"] == []
    with h5py.File(dest / "data/episode000000.hdf5", "r") as f:
        state, action = vectors(f, "state"), vectors(f, "action")
        assert list(f["vision"]) == ["cam_head"]
        np.testing.assert_array_equal(action[:-1], state[1:])
        np.testing.assert_allclose(state[:, 7:13], -1 - state[:, :6], atol=1e-6)
        np.testing.assert_array_equal(state[:, 13], 1 - state[:, 6])
        assert action[-1, 7] == pytest.approx(-1.08)
        np.testing.assert_array_equal(rmbench_to_piper(action, robot_type="bi_piper"), action)
    stats = read_json(dest / "prepared/train/dataset_stats.json")
    assert stats["metadata"]["active_arm"] == "both"
    assert stats["metadata"]["piper_order"] == DUAL_MOTOR_NAMES
    assert stats["stats"]["action"]["q99"][7] < 0
    render(dest, 0, tmp_path / "dual.html")
    assert "right_gripper.pos" in (tmp_path / "dual.html").read_text()


@pytest.mark.parametrize("defect", ["right_alignment", "right_gripper"])
def test_dual_bad_right_data(tmp_path, defect):
    src = recording(tmp_path / "source", dual=True, defect=defect)
    with pytest.raises(ValueError, match="Episode"):
        convert(src, tmp_path / "failed", "test")
    assert not (tmp_path / "failed").exists()


def test_dual_cannot_fall_back_to_zero_padding(tmp_path):
    src = recording(tmp_path / "source", dual=True)
    info = read_json(src / "meta/info.json")
    info["features"]["action"]["names"] = MOTOR_NAMES
    write_json(src / "meta/info.json", info)
    with pytest.raises(ValueError, match="bi_piper"):
        convert(src, tmp_path / "failed", "test")


def test_mm_export_replay_and_legacy_isolation(tmp_path):
    src = recording(tmp_path / "source", dual=True, mm=True)
    render_recording(src, 1, tmp_path / "live.html", expected_count=3)
    assert 'gripperUnit="mm"' in (tmp_path / "live.html").read_text(encoding="utf-8")
    dest = tmp_path / "mm"
    info = convert(src, dest, "cake")
    assert info["format"] == "piper_head_v2" and validate(dest)["gripper_unit"] == "mm"
    with h5py.File(dest / "data/episode000000.hdf5", "r") as h:
        assert h.attrs["gripper_unit"] == "mm"
        x, y = vectors(h, "state"), vectors(h, "action")
        np.testing.assert_allclose(x[0, [6, 13]], [69.37, 45.125])
        np.testing.assert_allclose(y[0, [6, 13]], [66.62, 45.625])
        np.testing.assert_array_equal(y[:-1], x[1:])
    render(dest, 0, tmp_path / "converted.html")
    assert 'gripperUnit="mm"' in (tmp_path / "converted.html").read_text(encoding="utf-8")
    meta = read_json(dest / "prepared/train/dataset_stats.json")["metadata"]
    assert meta["gripper_unit"] == "mm" and meta["gripper_range"] == [0, 85]
    raw = read_json(src / "meta/info.json")
    raw.pop("piper_gripper_unit")
    write_json(src / "meta/info.json", raw)
    with pytest.raises(ValueError, match="binary"):
        convert(src, tmp_path / "invalid", "cake")
