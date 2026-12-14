"""Single-operator, loopback-only web recorder for the two Piper followers with opt-in teleoperation."""

import argparse
import base64
import json
import logging
import queue
import shutil
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import hw_to_dataset_features
from lerobot.robots.piper import BiPiper, BiPiperConfig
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
                self.path = path
                self.task = task
            else:
                self.ds = LeRobotDataset("local/" + self.path.name, root=self.path, **options)
                if self.ds.num_episodes != self.count:
                    raise RuntimeError("磁盘上的轨迹数已改变，停止追加")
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


class Command(BaseModel):
    op: str
    home_pose: tuple[int, ...] = Field(default=(), max_length=7)
    token: str = Field(default="", max_length=80)
    confirmed: bool = Field(default=False, strict=True)
    version: int
    task: str = Field(default="", max_length=300)


class Recorder:
    """The recorder owns camera, followers and dataset. HTTP only queues requests."""

    def __init__(self, root=ROOT, factory=make_robot):
        self.factory = factory
        self.follow = None
        self.home_op = None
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
        self.publish()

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
            "connected": self.robot is not None,
        }

    def stop_follow(self):
        self.lease.revoke()
        self.home_op = None
        if self.follow:
            self.follow.close()
            self.follow = None
            for reader in self.preview_inputs.values():
                reader.frames.clear()

    def release(self):
        self.stop_follow()
        if self.robot is not None:
            self.robot.disconnect()
            self.robot = None
        for reader in self.preview_inputs.values():
            reader.close()
        self.preview_inputs.clear()
        for reader in self.preview_outputs.values():
            reader.close()
        self.preview_outputs.clear()
        self.received = []
        self.rx.clear()
        self.rates = [None, None]
        self.jpg, self.joints, self.fps = "", [], 0

    def handle(self, cmd):
        if cmd.version != self.version:
            if cmd.op in HOME_TARGETS:
                self.lease.revoke()
            return
        self.version += 1
        op, s = cmd.op, self.session
        self.message = ""
        if op in ("disconnect", "save", "discard", "stop", "new", "retry"):
            self.stop_follow()
        if op in HOME_TARGETS:
            goal = HOME_TARGETS[op]
            try:
                if (
                    self.mode != "ready"
                    or not self.jpg
                    or not cmd.confirmed
                    or self.follow is not None
                    or cmd.home_pose != goal
                ):
                    raise InhibitError("请在预览页面重新确认回位目标")
                self.follow = Follow(self.robot, self.lease, cmd.token, goal)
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
        elif op == "connect" and self.mode == "offline":
            self.mode = "connecting"
            self.publish()
            self.robot = self.factory()
            self.robot.connect(calibrate=False)
            if self.factory is make_robot:
                for side in SIDES:
                    try:
                        self.preview_inputs[side] = Monitor(side + "leader", TARGET)
                        self.preview_outputs[side] = Monitor(side + "follower", POSE)
                    except OSError as exc:
                        logging.warning("No preview on %s leader: %s", side, exc)
            self.mode = "ready"
        elif op == "disconnect" and self.mode == "ready":
            self.release()
            self.mode = "offline"
        elif op == "new" and self.mode in ("ready", "offline"):
            s.close()
            self.session = Session(s.root)
            self.elapsed = 0
        elif op == "start" and self.mode == "ready":
            if self.follow and self.follow.phase != "active":
                raise ValueError("CAN startup in progress")
            s.start(self.robot, cmd.task)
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
        elif op == "save" and self.mode in ("recording", "review"):
            if s.frames < 2:
                raise ValueError("至少需要两帧数据")
            self.mode = "saving"
            self.publish()
            s.save()
            self.mode = "ready" if self.robot else "offline"
            self.message = f"已保存第 {s.count} 条示范，共 {s.frames} 帧"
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
        if self.follow:
            try:
                self.follow.step()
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
                            if self.mode == "saving":
                                raise
                            self.message = str(exc)
                            self.publish()
                    if self.robot is None:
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
                    self.release()
                    self.message = str(exc)[:350]
                    self.version += 1
                    if self.mode in ("recording", "saving", "review"):
                        self.mode = "review" if self.mode != "saving" and self.session.frames else "error"
                    else:
                        self.mode = "offline"
                    self.publish()
        finally:
            self.release()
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
        if cmd.version != recorder.view["version"]:
            raise HTTPException(409, "页面状态已变化")
        if cmd.op == "follow":
            phase = (recorder.view.get("follow") or {}).get("phase")
            if recorder.view["mode"] != "ready" or not cmd.confirmed or phase != "aligned":
                raise HTTPException(409, "Complete alignment first")
            try:
                recorder.lease.check(cmd.token, require_pulse=True)
            except InhibitError as exc:
                raise HTTPException(409, str(exc)) from None
        if cmd.op in HOME_TARGETS:
            if cmd.home_pose != HOME_TARGETS[cmd.op]:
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
            if cmd.op in HOME_TARGETS:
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
