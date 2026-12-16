"""Read local LeRobot v3 files without prompting the Hub or decoding adjacent episodes."""

import json
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from .portable.piper_contract import MOTOR_LAYOUTS, check_series, format_version


def local_path(root: Path, pattern: str, episode: dict, prefix: str, key: str = "") -> Path:
    path = (
        root
        / pattern.format(
            chunk_index=episode[f"{prefix}/chunk_index"],
            file_index=episode[f"{prefix}/file_index"],
            video_key=key,
        )
    ).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Expected a local dataset file under {root}: {path}")
    return path


class PiperReader:
    def __init__(self, root: Path, camera: str):
        self.root = root.resolve()
        info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        self.robot_type = info["robot_type"]
        self.gripper_unit = info.get("piper_gripper_unit", "binary")
        self.export_version = format_version(self.gripper_unit)
        if info["codebase_version"] != "v3.0" or self.robot_type not in MOTOR_LAYOUTS:
            raise ValueError("Expected a Piper LeRobot v3.0 recording")
        self.motor_names = MOTOR_LAYOUTS[self.robot_type]
        self.fps = float(info["fps"])
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Invalid FPS")
        self.image = "observation.images." + camera
        self.video = "videos/" + self.image
        features = info["features"]
        if features.get(self.image, {}).get("dtype") != "video":
            raise ValueError(f"Missing video channel {self.image}. Record with --dataset.video=true")
        self.image_shape = tuple(features[self.image]["shape"])
        self.indices = {}
        for key in ("observation.state", "action"):
            names = features[key]["names"]
            if sorted(names) != sorted(self.motor_names):
                raise ValueError(f"Expected {self.robot_type} joint and gripper names in {key}: {names}")
            self.indices[key] = [names.index(name) for name in self.motor_names]
        self.data_path = info["data_path"]
        self.video_path = info["video_path"]
        rows = pq.read_table(self.root / "meta/tasks.parquet").to_pylist()
        self.tasks = {r["task_index"]: r["task"].strip() for r in rows}
        columns = [
            "episode_index",
            "dataset_from_index",
            "dataset_to_index",
            "length",
            "data/chunk_index",
            "data/file_index",
            *(f"{self.video}/{k}" for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")),
        ]
        self.episodes = []
        for path in sorted((self.root / "meta/episodes").glob("chunk-*/file-*.parquet")):
            self.episodes.extend(pq.read_table(path, columns=columns).to_pylist())
        self.episodes.sort(key=lambda row: row["episode_index"])
        if not self.episodes or len(self.episodes) != info["total_episodes"]:
            raise ValueError("Missing episode metadata. Finalize the recording before export.")
        cursor = 0
        self.max_video_error = 0.0
        for i, row in enumerate(self.episodes):
            if (
                row["episode_index"] != i
                or row["dataset_from_index"] != cursor
                or row["dataset_to_index"] != cursor + row["length"]
            ):
                raise ValueError(f"Broken episode boundaries at {i}")
            cursor += row["length"]
        if cursor != info["total_frames"]:
            raise ValueError("Frame count does not match meta/info.json")

    def read(self, episode):
        i = episode["episode_index"]
        path = local_path(self.root, self.data_path, episode, "data")
        table = pq.read_table(
            path,
            columns=["index", "frame_index", "timestamp", "task_index", *self.indices],
            filters=[("episode_index", "=", i)],
        )
        n = episode["length"]
        if len(table) != n or not np.array_equal(table["frame_index"].to_numpy(), np.arange(n)):
            raise ValueError(f"Missing, unordered or duplicate frames in episode {i}")
        if not np.array_equal(table["index"].to_numpy(), episode["dataset_from_index"] + np.arange(n)):
            raise ValueError(f"Global row indices disagree with episode {i}")
        task_ids = table["task_index"].unique().to_pylist()
        if len(task_ids) != 1 or not self.tasks.get(task_ids[0]):
            raise ValueError(f"Expected one non-empty instruction in episode {i}")
        times = table["timestamp"].to_numpy().astype(np.float64)
        state, action = [
            np.asarray(table[k].to_pylist(), dtype=np.float32)[:, order] for k, order in self.indices.items()
        ]
        check_series(state, action, times, self.fps, self.gripper_unit)
        return state, action, times, self.tasks[task_ids[0]]

    def images(self, episode, times):
        """Seek to the previous keyframe and match every requested timestamp by presentation time."""
        path = local_path(self.root, self.video_path, episode, self.video, self.image)
        start = episode[self.video + "/from_timestamp"]
        end = episode[self.video + "/to_timestamp"]
        tolerance = 0.45 / self.fps
        if not (0 <= start < end and abs(end - start - len(times) / self.fps) <= tolerance):
            raise ValueError(f"Unexpected episode video interval {start}..{end} in {path}")
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if start > 0:
                container.seek(
                    max(0, int((start - tolerance) / float(stream.time_base))), stream=stream, backward=True
                )
            frames = iter(container.decode(stream))
            for index, timestamp in enumerate(start + times):
                for frame in frames:
                    if frame.pts is None:
                        raise ValueError(f"No presentation timestamp in {path}")
                    delta = float(frame.time) - timestamp
                    if delta >= -tolerance:
                        break
                else:
                    raise ValueError(f"Video ends early at frame {index} in {path}")
                if abs(delta) > tolerance:
                    raise ValueError(f"Video/state mismatch at frame {index} in {path}: {delta:.6f}s")
                self.max_video_error = max(self.max_video_error, abs(delta))
                rgb = frame.to_ndarray(format="rgb24")
                if rgb.shape != self.image_shape:
                    raise ValueError(f"Unexpected RGB shape {rgb.shape} in {path}")
                yield cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
