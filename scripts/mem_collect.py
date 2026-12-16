"""Single-operator, loopback-only web recorder for the two Piper followers with opt-in teleoperation."""

import argparse
import base64
import json
import logging
import queue
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import hw_to_dataset_features
from lerobot.robots.piper import BiPiper, BiPiperConfig
from lerobot.robots.piper.collection_checks import StationCheck, connection_failure
from lerobot.robots.piper.software_follow import (
    POSE,
    SIDES,
    TARGET,
    Follow,
    InhibitError,
    Lease,
    Monitor,
    fresh_values,
    telemetry,
)

MOUNT = Path("/media/fuxin/data")
ROOT = MOUNT / "zwr" / "mem_collect"
SERIAL = "215322071939"
FPS = 30
IMAGE = "observation.images.primary"
LIMIT = 120


def read_station_home():
    profile = json.loads(Path(__file__).with_name("mem_collect_home.json").read_text(encoding="utf-8"))
    pose = (*profile["joint_mdeg"], profile["gripper_um"])
    if len(pose) != 7 or not all(type(x) is int for x in pose):
        raise ValueError("请核对 mem_collect_home.json 中的六个关节角和夹爪开度")
    return pose


HOME_POSE = read_station_home()
# The server chooses the entire goal. Joint zero never means closing the grippers.
HOME_TARGETS = {
    "home_preset": HOME_POSE,
    "home_joint_zero": (0,) * 6 + (HOME_POSE[6],),
}
# Role-only uses the same validated station profile but never runs the home sequence.
CONTROL_GOALS = {**HOME_TARGETS, "restore_roles": HOME_POSE, "continuous": HOME_POSE}


def make_robot():
    camera = RealSenseCameraConfig(
        serial_number_or_name=SERIAL, width=640, height=480, fps=FPS, use_depth=False
    )
    return BiPiper(
        BiPiperConfig(
            left_can_name="leftfollower",
            right_can_name="rightfollower",
            use_external_commands=True,
            record_external_actions=True,
            gripper_feedback_mm=True,
            cameras={"primary": camera},
            feedback_timeout_s=0.5,
        )
    )


class Session:
    """Finalize every accepted episode so a later interruption cannot lose its footer."""

    def __init__(self, root):
        self.root = root
        self.task = ""
        self.path = None
        self.count = 0
        self.frames = 0
        self.ds = None
        self.previous = None

    def start(self, robot, task):
        task = task.strip()
        if not task or len(task) > 300:
            raise ValueError("请填写任务描述（最多 300 字）")
        if self.root == ROOT and not MOUNT.is_mount():
            raise ValueError("数据盘未挂载，已阻止写入系统盘")
        if shutil.disk_usage(self.root).free < 2 * 1024**3:
            raise ValueError("数据盘可用空间不足 2 GiB")
        if self.task and task != self.task:
            raise ValueError("切换任务请先新建数据集")
        if self.ds is None:
            options = {"streaming_encoding": True, "vcodec": "libsvtav1", "encoder_threads": 2}
            if self.path is None:
                name = datetime.now().strftime("piper_%Y%m%d_%H%M%S_") + uuid4().hex[:8]
                path = self.root / name
                features = {
                    **hw_to_dataset_features(robot.action_features, "action"),
                    **hw_to_dataset_features(robot.observation_features, "observation"),
                }
                self.ds = LeRobotDataset.create(
                    "local/" + name,
                    FPS,
                    root=path,
                    robot_type="bi_piper",
                    features=features,
                    use_videos=True,
                    **options,
                )
                # Persist the unit before the first take and keep it in the metadata writer.
                from lerobot.datasets.utils import write_info

                self.ds.meta.info["piper_gripper_unit"] = "mm"
                write_info(self.ds.meta.info, path)
                self.path = path
                self.task = task
            else:
                info = json.loads((self.path / "meta/info.json").read_text(encoding="utf-8"))
                if info.get("piper_gripper_unit") != "mm":
                    raise ValueError("旧批次为二值夹爪，请新建毫米数据集")
                writer = LeRobotDataset("local/" + self.path.name, root=self.path, **options)
                if writer.num_episodes != self.count:
                    writer.finalize()
                    raise RuntimeError("磁盘上的轨迹数已改变，停止追加")
                self.ds = writer
        self.previous = None
        self.frames = 0

    def sample(self, state, image):
        # Same external-action alignment as lerobot_record.record_loop. No CAN writes.
        if self.previous is not None:
            prev, rgb = self.previous
            self.ds.add_frame({"observation.state": prev, IMAGE: rgb, "action": state, "task": self.task})
            self.frames += 1
        self.previous = state.copy(), image.copy()

    def discard(self):
        if self.ds is not None and self.frames:
            self.ds.clear_episode_buffer(delete_images=False)
        self.previous = None
        self.frames = 0

    def save(self):
        if self.frames < 2:
            raise ValueError("有效帧不足，请重录")
        self.ds.save_episode()
        self.ds.finalize()
        self.ds = None
        self.previous = None
        self.count += 1

    def close(self):
        if self.ds is not None:
            self.ds.finalize()
            self.ds = None


def verify_latest(session):
    """Read back the finalized files. Never append or re-save when validation fails."""
    from lerobot.datasets.piper_rmbench.reader import PiperReader

    reader = PiperReader(session.path, "primary")
    episode = reader.episodes[-1]
    if len(reader.episodes) != session.count or episode["length"] != session.frames:
        raise ValueError("磁盘条数或帧数与本次录制不一致")
    state, action, times, task = reader.read(episode)
    if task != session.task or state.shape != action.shape or state.shape != (session.frames, 14):
        raise ValueError("任务描述或双臂字段异常")
    if sum(1 for _ in reader.images(episode, times)) != session.frames:
        raise ValueError("视频与关节帧数不符")
    if reader.gripper_unit == "mm":
        widths = np.vstack((state[:, 6::7], action[-1, 6::7]))
        report = "，".join(
            f"{label}夹爪 {values.min():.2f}–{values.max():.2f} mm"
            + ("（几乎无变化）" if np.ptp(values) < 0.1 else "")
            for label, values in zip(("左", "右"), widths.T, strict=True)
        )
        return report
    return ""


def render_saved_episode(path, episode, output, count):
    # Import the media stack in the worker too, so failures leave camera capture running.
    from lerobot.datasets.piper_rmbench.preview import render_recording

    render_recording(path, episode, output, expected_count=count)


class Command(BaseModel):
    op: str
    home_pose: tuple[int, ...] = Field(default=(), max_length=7)
    token: str = Field(default="", max_length=80)
    confirmed: bool = Field(default=False, strict=True)
    version: int
    task: str = Field(default="", max_length=300)
    verify: bool = Field(default=False, strict=True)
    continuous: bool = Field(default=False, strict=True)
    episode: int = Field(default=0, ge=0)
    task_name: str = Field(default="", max_length=64)


class RestoreOnly(Follow):
    """Use confirmed-home ownership and checks, ending before arming or sending any pose."""

    complete = False

    def setup(self, state, tick, now):
        if self.phase != "checking" or any(
            mid in out.frames for out in self.outputs.values() for mid in TARGET
        ):
            raise InhibitError("状态变化或从臂总线已有目标，已取消恢复")
        self.complete = self.recovery.ready(self, state, tick, now)

    def write(self, side, method, *args):
        if method not in ("SearchPiperFirmwareVersion", "MotionCtrl_2"):
            raise InhibitError("独立恢复禁止使能或下发位置")
        super().write(side, method, *args)


class Recorder:
    """The recorder owns camera, followers and dataset. HTTP only queues requests."""

    def __init__(self, root=ROOT, factory=make_robot):
        self.factory = factory
        self.follow = None
        self.home_op = None
        self.cycle_token = None
        self.lease = Lease()
        self.session = Session(root)
        self.commands = queue.Queue(maxsize=1)
        self.halt = threading.Event()
        self.robot = None
        self.mode = "offline"
        self.message = ""
        self.version = 0
        self.start_at = self.elapsed = self.fps = 0
        self.heartbeat = time.monotonic()
        self.jpg = ""
        self.rx = {}
        self.preview_inputs = {}
        self.preview_outputs = {}
        self.received = []
        self.used_follow = False
        self.rates = [None, None]
        self.joints = []
        self.check = self.diagnostics = None
        self.export_dir = self.replay = self.archive = None
        self.replay_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="saved-replay")
        self.replay_job = None
        self.saved_replays = {}
        self.publish()

    def end_check(self):
        if self.check is not None:
            self.check.close()
            self.check = None
        self.diagnostics = None

    def begin_check(self):
        self.end_check()
        if self.factory is make_robot:
            root = self.session.root
            self.check = StationCheck(root, MOUNT if root == ROOT else None, HOME_POSE, SERIAL)
            self.diagnostics = self.check.result()

    def begin_replay(self, episode):
        session = self.session
        if self.mode != "ready" or self.robot is None or self.follow is not None or self.check is not None:
            raise ValueError("请在自检完成、跟随停止后生成单条回放")
        if not session.path or not 0 <= episode < session.count:
            raise ValueError("请选择已保存的示范")
        if session.root == ROOT and not MOUNT.is_mount():
            raise ValueError("数据盘未挂载")
        number = episode + 1
        if number in self.saved_replays and self.saved_replays[number].is_file():
            self.message = f"第 {number} 条回放已就绪"
            return
        output = session.root.parent / "previews" / session.path.name / f"ep{number}_{uuid4().hex}.html"
        # The worker receives immutable file locations, never the live Session or robot.
        future = self.replay_pool.submit(render_saved_episode, session.path, episode, output, session.count)
        self.replay_job = number, output, future
        self.message = f"正在生成第 {number} 条回放，实时预览保持连接…"

    def finish_replay(self):
        if not self.replay_job or not self.replay_job[2].done():
            return
        number, output, future = self.replay_job
        self.replay_job = None
        try:
            future.result()
        except Exception as exc:
            logging.exception("Saved episode replay failed")
            self.message = f"第 {number} 条回放生成失败。{str(exc)[:250]}"
        else:
            self.saved_replays = {**self.saved_replays, number: output}
            self.message = f"第 {number} 条回放已就绪，可打开核对或继续采集"
        self.version += 1
        self.publish()

    def process_dataset(self, cmd):
        # Only the current finalized session is accepted. No paths come from HTTP.
        session = self.session
        if self.mode != "offline" or self.robot is not None or not session.count:
            self.message = "请先保存本批数据并断开设备"
            return
        self.mode = "processing"
        self.message = "正在转换并生成回放…" if cmd.op == "preview" else "正在打包并校验…"
        self.publish()
        try:
            if session.root == ROOT and not MOUNT.is_mount():
                raise ValueError("数据盘未挂载")
            # A discarded last attempt can leave an empty appender open.
            if session.ds is not None:
                if session.frames:
                    raise ValueError("还有未确认的录制数据")
                session.close()
            if cmd.op == "preview":
                from lerobot.datasets.piper_rmbench.export import convert
                from lerobot.datasets.piper_rmbench.preview import render

                if cmd.episode >= session.count:
                    raise ValueError("示范序号超出范围")
                if self.export_dir is None:
                    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,63}", cmd.task_name):
                        raise ValueError("任务短名仅支持字母、数字、下划线和短横线")
                    name = f"{cmd.task_name}_{session.path.name}_{uuid4().hex[:8]}"
                    target = session.root.parent / "exports" / name
                    info = convert(session.path, target, cmd.task_name)
                    if info["episodes"] != session.count or info["instruction"] != session.task:
                        raise ValueError("转换后的示范数或任务描述不一致")
                    self.export_dir = target
                path = self.export_dir.with_name(
                    f"{self.export_dir.name}_ep{cmd.episode}_{uuid4().hex[:8]}.html"
                )
                render(self.export_dir, cmd.episode, path)
                self.replay = path
                self.message = f"已生成第 {cmd.episode + 1} 条回放，请打开核对"
            else:
                from lerobot.datasets.piper_rmbench.export import package

                if not self.replay or not self.export_dir or self.archive or not cmd.confirmed:
                    raise ValueError("请先核对本批回放，已打包的批次无需重复操作")
                archive = self.export_dir.with_suffix(".tar.zst")
                package(self.export_dir, archive)
                self.archive = archive
                self.message = "打包校验通过，压缩包已保存在采集机"
        except Exception as exc:
            logging.exception("Dataset post-processing failed")
            self.message = f"处理失败，原始数据保留。{str(exc)[:250]}"
        finally:
            self.mode = "offline"

    def close_preview(self):
        for monitors in (self.preview_inputs, self.preview_outputs):
            for reader in monitors.values():
                reader.close()
            monitors.clear()
        self.received = []

    def open_preview(self):
        self.close_preview()
        for side in SIDES:
            try:
                self.preview_inputs[side] = Monitor(side + "leader", TARGET)
                self.preview_outputs[side] = Monitor(side + "follower", POSE)
            except OSError as exc:
                logging.warning("No preview on %s: %s", side, exc)

    def preview_rows(self):
        now = time.time()
        rows = []
        for side in SIDES:
            if side not in self.preview_inputs or side not in self.preview_outputs:
                return []
            rows.append(
                telemetry(
                    fresh_values(self.preview_inputs[side].frames, TARGET, now, 0.5),
                    fresh_values(self.preview_outputs[side].frames, POSE, now, 0.12),
                )
            )
        return rows

    def publish(self):
        s = self.session
        self.view = {
            "mode": self.mode,
            "diagnostics": self.diagnostics,
            "export_dir": str(self.export_dir or ""),
            "replay": self.replay.name if self.replay else "",
            "previewing": self.replay_job[0] if self.replay_job else None,
            "saved_replays": {str(n): path.name for n, path in self.saved_replays.items()},
            "archive": str(self.archive or ""),
            "home_pose": HOME_POSE,  # Older clients only offer the preset.
            "home_targets": HOME_TARGETS,
            "preview_rows": self.preview_rows() if not self.follow else [],
            "follow": {**self.follow.info(), "home_op": self.home_op} if self.follow else None,
            "version": self.version,
            "message": self.message,
            "task": s.task,
            "path": str(s.path or s.root),
            "count": s.count,
            "frames": s.frames,
            "elapsed": round(self.elapsed, 1),
            "fps": round(self.fps, 1),
            "jpg": self.jpg,
            "joints": self.joints,
            "serial": SERIAL,
            "limit": LIMIT,
            "leaders": self.rates.copy(),
            "targets": self.received,
            "used_follow": self.used_follow,
            "continuous": self.cycle_token is not None,
            "gripper_unit": "mm",
            "connected": self.robot is not None,
        }

    def stop_follow(self):
        self.cycle_token = None
        self.lease.revoke()
        self.home_op = None
        if self.follow:
            self.follow.close()
            self.follow = None
            for reader in self.preview_inputs.values():
                reader.frames.clear()

    def prepare_cycle(self, task):
        """No motion while preparing a writer, draining old feedback and rechecking the station."""
        self.mode = "preparing"
        self.publish()
        try:
            self.lease.check(self.cycle_token)
            self.session.start(self.robot, task)
            self.elapsed = 0
            self.lease.check(self.cycle_token)
            if self.factory is make_robot:
                self.open_preview()
            self.begin_check()
        except Exception as exc:
            self.cancel_cycle(exc)

    def cancel_cycle(self, exc):
        self.end_check()
        self.stop_follow()
        self.mode = "ready" if self.robot else "offline"
        self.version += 1
        self.message = (self.message + " " if self.message else "") + f"连续遥操已停止。{exc}"
        self.publish()

    def advance_cycle(self):
        try:
            self.lease.check(self.cycle_token)
            if self.check is not None:
                return
            if (self.diagnostics or {}).get("level") not in ("ok", "wait"):
                raise InhibitError("自检未通过，请核对设备诊断")
            self.lease.check(self.cycle_token, require_pulse=True)
            self.home_op = "home_preset"
            self.follow = Follow(self.robot, self.lease, self.cycle_token, HOME_POSE)
            self.mode = "ready"
            self.publish()
        except Exception as exc:
            self.cancel_cycle(exc)

    def release(self):
        self.end_check()
        self.stop_follow()
        if self.robot is not None:
            self.robot.disconnect()
            self.robot = None
        self.close_preview()
        self.rx.clear()
        self.rates = [None, None]
        self.jpg, self.joints, self.fps = "", [], 0

    def handle(self, cmd):
        if cmd.version != self.version or self.replay_job is not None:
            if cmd.op in CONTROL_GOALS:
                self.lease.revoke()
            return
        self.version += 1
        op, s = cmd.op, self.session
        cycling = self.cycle_token is not None
        if cycling or cmd.continuous:
            # A late keypress must never turn into a standalone recording after stop.
            if (
                not cycling
                or not cmd.continuous
                or not self.follow
                or self.follow.phase != "active"
                or cmd.token != self.cycle_token
                or not (
                    (self.mode == "ready" and op == "start")
                    or (self.mode == "recording" and op in ("save", "discard"))
                )
            ):
                self.publish()
                return
            try:
                self.lease.check(cmd.token, require_pulse=True)
            except InhibitError:
                self.publish()
                return
            if op == "save" and s.frames < 2:
                raise ValueError("至少需要两帧数据")
        self.message = ""
        if cycling and op in ("save", "discard"):
            # Do not run follower control across blocking video finalization or CAN buffers.
            self.follow.close(keep_lease=True)
            self.follow = None
            self.home_op = None
        elif op in ("disconnect", "save", "discard", "stop", "new", "retry"):
            self.stop_follow()
        if op in CONTROL_GOALS:
            goal = CONTROL_GOALS[op]
            try:
                if (
                    self.mode != "ready"
                    or not self.jpg
                    or not cmd.confirmed
                    or self.follow is not None
                    or cmd.home_pose != goal
                ):
                    raise InhibitError("请在预览页面重新确认回位目标")
                self.end_check()
                if op == "continuous":
                    self.cycle_token = cmd.token
                    self.prepare_cycle(cmd.task)
                    self.publish()
                    return
                controller = RestoreOnly if op == "restore_roles" else Follow
                self.follow = controller(self.robot, self.lease, cmd.token, goal)
                self.home_op = op
            except Exception as exc:
                self.stop_follow()
                self.message = f"回位未启动。{exc}"
        elif op == "follow":
            try:
                if self.mode != "ready" or not cmd.confirmed or self.follow is None:
                    raise InhibitError("请先完成回位")
                self.follow.confirm(cmd.token)
            except Exception as exc:
                self.stop_follow()
                self.message = f"跟随未开启。{exc}"
        elif op == "recheck" and self.mode == "ready" and self.follow is None:
            self.begin_check()
        elif op == "preview" and self.mode == "ready":
            self.begin_replay(cmd.episode)
        elif op in ("preview", "package"):
            self.process_dataset(cmd)
        elif op == "connect" and self.mode == "offline":
            self.diagnostics = None
            self.mode = "connecting"
            self.publish()
            self.robot = self.factory()
            self.robot.connect(calibrate=False)
            if self.factory is make_robot:
                self.open_preview()
            self.mode = "ready"
            self.begin_check()
        elif op == "disconnect" and self.mode == "ready":
            self.release()
            self.mode = "offline"
        elif op == "new" and self.mode in ("ready", "offline"):
            s.close()
            self.session = Session(s.root)
            self.saved_replays = {}
            self.export_dir = self.replay = self.archive = None
            self.elapsed = 0
        elif op == "start" and self.mode == "ready":
            if self.follow and self.follow.phase != "active":
                raise ValueError("CAN startup in progress")
            if cycling:
                if s.ds is None or cmd.task.strip() != s.task:
                    raise ValueError("当前任务或写入器已变化，请停止遥操并重新检查")
            else:
                s.start(self.robot, cmd.task)
            self.end_check()
            self.used_follow = self.follow is not None
            self.start_at = time.monotonic()
            self.elapsed = 0
            self.mode = "recording"
        elif op == "stop" and self.mode == "recording":
            self.mode = "review"
        elif op == "retry" and self.robot is not None and self.mode in ("recording", "review"):
            s.discard()
            if self.used_follow:
                self.mode = "ready"
                self.elapsed = 0
                self.message = "本段已放弃。请重新回位并确认跟随后再开始录制。"
                self.publish()
                return
            s.start(self.robot, s.task)
            self.start_at = time.monotonic()
            self.elapsed = 0
            self.mode = "recording"
        elif op == "discard" and self.mode in ("recording", "review"):
            s.discard()
            self.elapsed = 0
            self.mode = "ready" if self.robot else "offline"
            if cycling:
                self.message = "已放弃本段，保存条数未变"
                self.prepare_cycle(s.task)
        elif op == "save" and self.mode in ("recording", "review"):
            if s.frames < 2:
                raise ValueError("至少需要两帧数据")
            self.mode = "saving"
            self.publish()
            s.save()
            self.export_dir = self.replay = self.archive = None
            self.message = f"已保存第 {s.count} 条示范，共 {s.frames} 帧"
            if cmd.verify or cycling:
                self.mode = "verifying"
                saved = self.message
                self.message = f"{saved}，正在读回视频与关节数据"
                self.publish()
                self.message = saved
                try:
                    report = verify_latest(s)
                    self.message += "，视频与双臂数据验收通过"
                    if report:
                        self.message += "。" + report
                except Exception as exc:
                    self.stop_follow()
                    logging.exception("Saved episode verification failed")
                    self.message += f"。验收失败，请保留原文件并核查。{str(exc)[:200]}"
            if self.cycle_token is not None:
                self.prepare_cycle(s.task)
                self.publish()
                return
            # Verification may have blocked preview long enough to queue old CAN frames.
            # Reopen the preview listeners only after all control has ended.
            if self.robot is not None and self.factory is make_robot:
                self.open_preview()
            self.mode = "ready" if self.robot else "offline"
        else:
            self.message = "当前状态不支持此操作"
        self.publish()

    def tick(self, now, preview):
        obs = self.robot.get_observation()
        state = np.asarray([obs[k] for k in self.robot.action_features], dtype=np.float32)
        rgb = obs["primary"]
        if state.shape != (14,) or not np.isfinite(state).all():
            raise RuntimeError("关节数据异常")
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise RuntimeError("俯视图像格式异常")
        for monitors in (self.preview_inputs, self.preview_outputs):
            for side, reader in tuple(monitors.items()):
                try:
                    reader.read()
                except (InhibitError, OSError) as exc:
                    logging.warning("CAN preview: %s", exc)
                    monitors.pop(side).close()
        if self.preview_inputs:
            self.received = [
                [
                    round(max(0, time.time() - r.frames[mid][0]), 1) if r and mid in r.frames else None
                    for mid in TARGET
                ]
                for r in (self.preview_inputs.get(side) for side in SIDES)
            ]
        if self.check:
            result = self.check.sample(self.robot)
            if result:
                self.diagnostics = result
                self.check = None
        if self.mode == "preparing":
            self.advance_cycle()
        if self.follow:
            try:
                self.follow.step()
                if self.cycle_token and self.follow.phase == "sync":
                    alignment = self.follow.alignment
                    if alignment.stage == "aligned" and not alignment.approved.is_set():
                        self.follow.confirm(self.cycle_token)
                if isinstance(self.follow, RestoreOnly) and self.follow.complete:
                    changed = list(self.follow.recovery.requested)
                    self.stop_follow()
                    self.version += 1
                    self.message = (
                        "角色恢复完成，" + "、".join(changed) if changed else "本次未发现可恢复的角色"
                    )
                    self.begin_check()
                    self.publish()
            except Exception as exc:
                logging.warning("Following stopped: %s", exc)
                self.stop_follow()
                self.version += 1
                self.message = f"已停止下发目标，电机可能仍使能。{exc}"
                if self.mode == "recording":
                    self.mode = "review" if self.session.frames else "ready"
                self.publish()
        if self.mode == "recording":
            self.session.sample(state, rgb)
            self.elapsed = now - self.start_at
            if self.elapsed >= LIMIT or now - self.heartbeat > 8:
                self.stop_follow()
                self.mode = "review"
                self.message = "达到时间上限或浏览器断开，已停止并保留本段，等待保存"
                self.version += 1
        if preview:
            ok, jpg = cv2.imencode(
                ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 78]
            )
            if not ok:
                raise RuntimeError("预览编码失败")
            self.jpg = base64.b64encode(jpg).decode("ascii")
            self.joints = state.tolist()
            self.publish()

    def measure_leaders(self, dt):
        # Link RX counters only. A quiet leader port does not prove a failed pairing.
        for idx, bus in enumerate(("leftleader", "rightleader")):
            try:
                count = int(Path("/sys/class/net", bus, "statistics/rx_packets").read_text())
                prev = self.rx.get(bus)
                self.rates[idx] = (
                    round((count - prev) / dt, 1) if prev is not None and count >= prev else None
                )
                self.rx[bus] = count
            except (OSError, ValueError):
                self.rates[idx] = None

    def run(self):
        refresh = samples = 0
        last = deadline = time.monotonic()
        try:
            while not self.halt.is_set():
                try:
                    cmd = self.commands.get(timeout=0.1 if self.robot is None else 0)
                except queue.Empty:
                    cmd = None
                try:
                    if cmd is not None:
                        try:
                            self.handle(cmd)
                        except ValueError as exc:
                            if self.mode in ("saving", "connecting"):
                                raise
                            self.message = str(exc)
                            self.publish()
                    self.finish_replay()
                    if self.robot is None:
                        last = deadline = time.monotonic()
                        samples = 0
                        continue
                    now = time.monotonic()
                    if self.mode in ("ready", "review") and now - self.heartbeat > 30:
                        self.release()
                        if self.mode == "ready":
                            self.mode = "offline"
                        self.version += 1
                        self.publish()
                        continue
                    samples += 1
                    if now - last >= 1:
                        self.measure_leaders(now - last)
                        self.fps, last, samples = samples / (now - last), now, 0
                    self.tick(now, now >= refresh)
                    if now >= refresh:
                        refresh = now + 0.095
                    deadline = max(deadline + 1 / FPS, now)
                    self.halt.wait(max(0, deadline - time.monotonic()))
                except Exception as exc:
                    logging.exception("Capture interrupted")
                    connecting = self.mode == "connecting" or self.check is not None
                    self.release()
                    self.message = str(exc)[:350]
                    if connecting and self.factory is make_robot:
                        self.diagnostics = connection_failure(self.message)
                    self.version += 1
                    if self.mode in ("recording", "saving", "review"):
                        self.mode = "review" if self.mode != "saving" and self.session.frames else "error"
                    else:
                        self.mode = "offline"
                    self.publish()
        finally:
            self.release()
            self.replay_pool.shutdown(wait=True)
            self.session.close()


def create_app(recorder):
    @asynccontextmanager
    async def lifespan(app):
        worker = threading.Thread(target=recorder.run, name="piper-capture")
        worker.start()
        try:
            yield
        finally:
            recorder.lease.revoke()
            recorder.halt.set()
            worker.join()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def secure(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Frame-Options": "DENY",
                "Cross-Origin-Resource-Policy": "same-origin",
            }
        )
        return response

    @app.get("/", response_class=HTMLResponse)
    def index():
        return Path(__file__).with_suffix(".html").read_text(encoding="utf-8")

    @app.get("/replay/{filename}")
    def replay(filename: str):
        allowed = [recorder.replay, *recorder.saved_replays.values()]
        path = next((p for p in allowed if p and p.name == filename), None)
        if not path or path.is_symlink() or not path.is_file():
            raise HTTPException(404, "回放不可用，请重新生成")
        return FileResponse(
            path, media_type="text/html", headers={"Content-Security-Policy": "sandbox allow-scripts"}
        )

    @app.get("/status")
    def status():
        recorder.heartbeat = time.monotonic()
        return recorder.view

    @app.post("/control", status_code=202)
    def control(request: Request, cmd: Command):
        if request.headers.get("origin") != "http://" + request.headers.get("host", ""):
            raise HTTPException(403, "需要同源请求")
        if cmd.op in ("align", "home_zero"):
            # Earlier confirmations did not describe the new shared destination.
            raise HTTPException(409, "旧版对齐操作已停用，请刷新页面并重新选择回位目标")
        if cmd.op == "halt":
            recorder.lease.revoke()
            return {"accepted": True}
        if cmd.op == "pulse":
            if not recorder.lease.renew(cmd.token):
                raise HTTPException(409, "No active control lease")
            return {"accepted": True}
        view = recorder.view
        if cmd.version != view["version"]:
            raise HTTPException(409, "页面状态已变化")
        if view["previewing"] or view["mode"] in (
            "saving",
            "verifying",
            "processing",
            "connecting",
            "preparing",
        ):
            raise HTTPException(409, "请等待当前操作完成")
        if view["continuous"] or cmd.continuous:
            if not (
                view["continuous"]
                and cmd.continuous
                and (view["follow"] or {}).get("phase") == "active"
                and (
                    (cmd.op == "start" and view["mode"] == "ready")
                    or (cmd.op in ("save", "discard") and view["mode"] == "recording")
                )
            ):
                raise HTTPException(409, "等待跟随就绪后再操作")
            try:
                recorder.lease.check(cmd.token, require_pulse=True)
            except InhibitError as exc:
                raise HTTPException(409, str(exc)) from None
        if cmd.op == "continuous" and not cmd.task.strip():
            raise HTTPException(409, "请先填写任务描述")
        if cmd.op == "preview" and (
            view["mode"] not in ("ready", "offline")
            or view["follow"]
            or (view.get("diagnostics") or {}).get("level") == "pending"
            or cmd.episode >= view["count"]
        ):
            raise HTTPException(409, "请先保存本段、停止跟随，并选择已保存的示范")
        if cmd.op == "package" and view["mode"] != "offline":
            raise HTTPException(409, "整批打包前请先断开设备")
        if cmd.op == "recheck" and (recorder.view["mode"] != "ready" or recorder.view["follow"]):
            raise HTTPException(409, "只能在空闲预览期间重新自检")
        if cmd.op == "follow":
            phase = (recorder.view.get("follow") or {}).get("phase")
            if recorder.view["mode"] != "ready" or not cmd.confirmed or phase != "aligned":
                raise HTTPException(409, "Complete alignment first")
            try:
                recorder.lease.check(cmd.token, require_pulse=True)
            except InhibitError as exc:
                raise HTTPException(409, str(exc)) from None
        if cmd.op in CONTROL_GOALS:
            if cmd.home_pose != CONTROL_GOALS[cmd.op]:
                raise HTTPException(409, "回位目标已变化，请刷新并重新确认")
            if (
                recorder.view["mode"] != "ready"
                or not recorder.view["jpg"]
                or not cmd.confirmed
                or recorder.view["follow"]
            ):
                raise HTTPException(409, "Live preview and confirmation required")
            try:
                recorder.lease.claim(cmd.token)
            except InhibitError as exc:
                raise HTTPException(409, str(exc)) from None
        try:
            recorder.commands.put_nowait(cmd)
        except queue.Full:
            if cmd.op in CONTROL_GOALS:
                recorder.lease.revoke()
            raise HTTPException(409, "请等待前一项操作完成") from None
        return {"accepted": True}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    if not MOUNT.is_mount():
        raise SystemExit(f"Data volume unavailable: {MOUNT}")
    ROOT.mkdir(parents=True, exist_ok=True)
    uvicorn.run(create_app(Recorder()), host="127.0.0.1", port=options.port, access_log=False)
