"""Single device owner, one in-flight plan. Never queue control steps during inference."""

import base64
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

import cv2
import numpy as np

from .policy_client import EXECUTE, STRIDE, check_actions, observation
from .policy_controller import PolicyController, make_robot, state_vector

FPS = 30
MAX_PLAN_AGE = 0.50
LEASE = 0.70


class Runner:
    def __init__(
        self,
        client_factory,
        home,
        *,
        allow_motion=False,
        robot_factory=make_robot,
        controller_factory=PolicyController,
    ):
        self.robot_factory, self.client_factory = robot_factory, client_factory
        self.controller_factory = controller_factory
        self.home, self.allow_motion = home, allow_motion
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
        self.robot = self.controller = self.client = self.future = None
        self.owner = self.pending = self.interrupt = None
        self.deadline = 0
        self.pulsed = False
        self.version = 0
        self.mode = "offline"
        self.note = self.jpg = self.task = ""
        self.live = False
        self.step = self.steps = self.queries = self.ms = 0
        self.state, self.predicted = [], []
        self.view = {}
        self.publish()

    def publish(self):
        with self.lock:
            self.view = {
                "version": self.version,
                "mode": self.mode,
                "message": self.note,
                "jpg": self.jpg,
                "state": self.state,
                "prediction_unit": getattr(self.client, "gripper_unit", None),
                "target": self.predicted,
                "step": self.step,
                "steps": self.steps,
                "task": self.task,
                "live": self.live,
                "queries": self.queries,
                "latency_ms": self.ms,
                "allow_motion": self.allow_motion,
                "home": self.home,
                "phase": self.controller.phase if self.controller else None,
                "waiting": self.future is not None,
            }

    def command(self, cmd):
        # HTTP threads only alter the permit and mailbox, never touch SDK objects.
        with self.lock:
            now = time.monotonic()
            op = cmd.op
            if op == "stop":
                self.interrupt, self.pending, self.owner = "stop", None, None
                self.version += 1
                return
            if self.interrupt:
                raise ValueError("正在停止")
            if op == "pulse":
                if not self.owner or self.owner != cmd.token or now >= self.deadline:
                    raise ValueError("控制权已失效")
                self.deadline = now + LEASE
                self.pulsed = True
                return
            if self.version != cmd.version or self.pending or self.view["mode"] != self.mode:
                raise ValueError("状态已改变，请刷新")
            if self.owner and (cmd.token != self.owner or now >= self.deadline):
                raise ValueError("请使用原操作页面")
            allowed = {
                "connect": ("offline",),
                "disconnect": ("preview",),
                "predict": ("preview",),
                "home": ("preview",),
                "execute": ("armed",),
                "pause": ("running",),
                "resume": ("paused",),
            }
            if self.mode not in allowed.get(op, ()):
                raise ValueError("当前状态不支持此操作")
            motion = op in ("home", "execute") or (op == "resume" and self.live)
            if motion and (not self.allow_motion or not cmd.confirmed or tuple(cmd.home) != self.home):
                raise ValueError("需要启用真机模式并确认当前初始位")
            if op in ("execute", "predict") and not cmd.task.strip():
                raise ValueError("请输入训练时的完整任务描述")
            if op in ("home", "predict"):
                if len(cmd.token) < 24 or not self.jpg:
                    raise ValueError("需要实时画面和有效的控制页")
                self.pulsed = False
                self.owner = cmd.token
                self.deadline = now + LEASE
            if op == "pause":
                self.interrupt = "pause"
            else:
                self.pending = cmd
            self.version += 1

    def guard(self):
        with self.lock:
            if (
                self.shutdown.is_set()
                or self.interrupt
                or not self.owner
                or time.monotonic() >= self.deadline
            ):
                raise RuntimeError("操作已取消或控制页心跳超时")

    def _close_policy(self):
        if self.client:
            self.worker.submit(self.client.close)
        self.client = self.future = self.actions = self.previous = None
        self.blocks = []

    def finish(self, note, *, pause=False):
        self._close_policy()
        if not pause and self.controller:
            self.controller.close()
            self.controller = None
        with self.lock:
            if not pause:
                self.owner = None
                self.live = False
            self.mode = "paused" if pause else ("preview" if self.robot else "offline")
            self.version += 1
            self.note = note

    def _disconnect(self):
        robot, self.robot = self.robot, None
        self.jpg, self.state = "", []
        if robot:
            robot.disconnect()

    def _apply(self, cmd):
        self.note = ""
        if cmd.op == "connect":
            self.predicted = []
            self.mode = "connecting"
            self.publish()
            robot = self.robot_factory()
            robot.connect(calibrate=False)
            self.robot = robot
            self.mode = "preview"
        elif cmd.op == "disconnect":
            self._disconnect()
            self.mode = "offline"
        elif cmd.op == "home":
            self.guard()
            self.predicted = []
            self.controller = self.controller_factory(self.robot, self.home, self.guard)
            self.mode = "homing"
        else:
            self.guard()
            if cmd.op != "resume":
                self.task, self.steps = cmd.task.strip(), cmd.steps
                self.live = cmd.op == "execute"
            else:
                self.steps -= self.step
            if self.live and (not self.controller or self.controller.phase != "ready"):
                raise RuntimeError("从臂未就绪")
            self.step = self.queries = self.ms = 0
            self.predicted, self.blocks = [], []
            self.previous = self.actions = None
            self.client = self.client_factory()
            self.future = self.worker.submit(self.client.start, self.task, self.steps)
            self.mode = "starting"

    def _advance(self, rgb, state):
        self.guard()
        now = time.monotonic()
        if self.mode == "starting":
            if not self.future.done():
                return
            self.future.result()
            self.mode, self.future = "running", None
        unit = self.client.gripper_unit
        if not self.client.connected:
            raise ConnectionError("推理服务连接中断，剩余动作已丢弃")
        if self.future is not None:
            age = now - self.sent
            if self.live and age > MAX_PLAN_AGE:
                raise TimeoutError("模型响应超过 500 ms，已丢弃本轮动作")
            if not self.future.done():
                return
            self.actions = check_actions(self.future.result(), unit)
            self.future = None
            self.ms = round(age * 1000)
            self.queries += 1
        elif self.step % STRIDE == 0:
            model_state = state.copy()
            if unit == "binary":
                model_state[[6, 13]] = state[[6, 13]] >= 40.0
            block, self.previous = observation(self.step, rgb, model_state, self.previous)
            self.blocks.append(block)
            if self.step % EXECUTE == 0:
                self.sent = now
                self.future = self.worker.submit(self.client.plan, self.blocks, self.step)
                self.blocks, self.actions = [], None
                return

        action = self.actions[self.step % EXECUTE]
        self.predicted = action.tolist()
        if self.live:
            self.guard()
            self.controller.execute(action, gripper_unit=unit)
        self.step += 1
        if self.step == self.steps:
            self.finish("已到达步数上限，未自动回位")

    def tick(self, preview=True):
        with self.lock:
            op, self.interrupt = self.interrupt, None
            # A single POST never authorizes a home movement without a live operator.
            if (
                self.pending
                and self.pending.op == "home"
                and not self.pulsed
                and time.monotonic() < self.deadline
            ):
                cmd = None
            else:
                cmd, self.pending = self.pending, None
        if op:
            if op == "pause" and self.mode == "running":
                self.finish("已暂停。继续时重建历史并重新预测", pause=True)
            else:
                self.finish("已停止发送指令")
        elif cmd:
            self._apply(cmd)
        if not self.robot:
            return
        try:
            obs = self.robot.get_observation()
            rgb = obs["primary"]
            state = state_vector(obs)
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError("需要 640×480 RGB 图像")
            if self.controller:
                # BiPiper's preview tolerates older images. Require recent capture for motion.
                rgb = self.robot.cameras["primary"].read_latest(max_age_ms=150)
        except Exception:
            self.finish("设备读取失败")
            self._disconnect()
            raise
        self.state = state.tolist()
        if self.controller:
            self.controller.poll()
            if self.mode == "homing" and self.controller.phase == "ready":
                self.mode = "armed"
        if self.mode in ("running", "starting"):
            self._advance(rgb, state)
        elif self.mode == "paused":
            self.guard()
        if preview:
            ok, data = cv2.imencode(
                ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 78]
            )
            if not ok:
                raise RuntimeError("图像编码失败")
            self.jpg = base64.b64encode(data).decode()

    def run(self):
        frame = 0
        try:
            while not self.shutdown.is_set():
                start = time.monotonic()
                try:
                    self.tick(frame % 3 == 0 or not self.jpg)
                except Exception as exc:
                    logging.exception("PiPER deployment stopped")
                    self.finish(str(exc) or type(exc).__name__)
                self.publish()
                frame += 1
                # Never catch up by sending multiple commands after a missed tick.
                self.shutdown.wait(max(0, 1 / FPS - (time.monotonic() - start)))
        finally:
            self.shutdown.set()
            self.finish("退出")
            with suppress(Exception):
                self._disconnect()
            self.worker.shutdown(wait=True)
