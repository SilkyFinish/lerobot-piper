"""Follower-only station control. Never open a leader port or change BiPiper's read-only interface."""

import math
import os
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

SIDES = ("left", "right")
MOTORS = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper")
KEYS = tuple(f"{s}_{name}.pos" for s in SIDES for name in MOTORS)


def state_vector(obs):
    state = np.array([obs[key] for key in KEYS], dtype=np.float32)
    if (
        state.shape != (14,)
        or not np.isfinite(state).all()
        or np.any((state[[6, 13]] < 0) | (state[[6, 13]] > 85))
    ):
        raise ValueError("需要 14 维双臂反馈，夹爪为 0–85 mm")
    return state


def make_robot():
    from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
    from lerobot.robots.piper import BiPiper, BiPiperConfig

    camera = RealSenseCameraConfig(
        serial_number_or_name="215322071939", width=640, height=480, fps=30, use_depth=False
    )
    return BiPiper(
        BiPiperConfig(
            left_can_name="leftfollower",
            right_can_name="rightfollower",
            cameras={"primary": camera},
            feedback_timeout_s=0.1,
            gripper_feedback_mm=True,
        )
    )


def _station_lock(stack, hw):
    import fcntl

    fd = os.open(hw.LOCK, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    stack.callback(os.close, fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ("leftfollower", "rightfollower"):
        path = Path("/sys/class/net") / name
        if (path / "device/../serial").read_text().strip() != hw.SERIALS[name]:
            raise RuntimeError(f"{name} USB-CAN 序列号不符")
        if (path / "operstate").read_text().strip() != "up":
            raise RuntimeError(f"{name} 未启动")


class PolicyController:
    """Only instantiated after a confirmed home request. poll() runs independently of inference."""

    def __init__(self, robot, home, guard, *, hw=None, acquire=_station_lock):
        if hw is None:
            from lerobot.robots.piper import software_follow as hw
        self.hw, self.home, self.guard = hw, home, guard
        self.phase = "checking"
        self.arms, self.outputs, self.limits = {}, {}, {}
        self.started = self.tick = time.monotonic()
        self.requested = self.enabled = None
        self.enabled_drives = {}
        self.last = None
        self.stack = ExitStack()
        try:
            acquire(self.stack, hw)
            for side in SIDES:
                port = side + "follower"
                arm = robot.arms[side].piper
                if arm.GetCanName() != port:
                    raise ValueError(f"{side} 从臂端口不匹配")
                self.arms[side] = arm
                self.limits[side] = hw.station_limits(side)
                self._validate(side, home)
                out = hw.Monitor(port, (*hw.POSE, hw.STATUS, *hw.DRIVES, *hw.TARGET))
                self.outputs[side] = out
                self.stack.callback(out.close)
        except BaseException:
            self.close()
            raise

    def close(self):
        # Leave the last bounded position in effect. Never auto-disable loaded arms.
        self.phase = "closed"
        self.stack.close()

    def _validate(self, side, pose):
        if len(pose) != 7:
            raise ValueError("从臂目标应包含 6 个关节和夹爪")
        for i, (value, (low, high)) in enumerate(zip(pose, self.limits[side], strict=True)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{side} 轴 {i + 1} 目标 {value} 超出 [{low}, {high}]")

    def _write(self, side, method, *args):
        self.guard()
        if self.phase == "closed" or time.monotonic() - self.tick > 0.10:
            raise RuntimeError("控制已停止或反馈过期")
        result = getattr(self.arms[side], method)(*args)
        if result is False:
            raise RuntimeError(f"{side} {method} 调用失败")

    def _send(self, poses):
        # Validate BOTH targets before the first CAN write.
        for side in SIDES:
            self._validate(side, poses[side])
        for side in SIDES:
            self._write(side, "JointCtrl", *poses[side][:6])
            self._write(side, "GripperCtrl", poses[side][6], 500, 1, 0)
        self.last = poses

    def poll(self):
        self.guard()
        hw = self.hw
        tick = time.monotonic()
        if tick - self.tick > hw.MAX_GAP:
            raise TimeoutError("控制循环中断")
        self.tick = tick
        for monitor in self.outputs.values():
            monitor.read()
        if self.phase == "checking" and tick - self.started < 0.3:
            return
        now = time.time()
        status = {s: hw.feedback(s, self.outputs[s].frames, now) for s in SIDES}
        self.actual = {s: row[0] for s, row in status.items()}
        for side, (pose, mode, drives) in status.items():
            issue = hw.pose_limit_issue(pose, self.limits[side])
            if issue:
                raise RuntimeError(f"{side} {issue}")
            if self.phase in ("checking", "arming"):
                if any(mid in self.outputs[side].frames for mid in hw.TARGET):
                    raise RuntimeError(f"{side} 已有其他控制源")
                if self.phase == "checking" and any(drives) and not (all(drives) and mode):
                    raise RuntimeError(f"{side} 驱动状态异常")
                if any(
                    a and not b for a, b in zip(self.enabled_drives.get(side, drives), drives, strict=True)
                ):
                    raise RuntimeError(f"{side} 驱动失能")
                self.enabled_drives[side] = drives
            elif not mode or not all(drives):
                raise RuntimeError(f"{side} 控制模式或驱动使能丢失")
        if self.phase in ("checking", "arming"):
            self._arm(status)
            return
        grippers = all(m.frames[hw.POSE[-1]][1][6] & 0x40 for m in self.outputs.values())
        if self.phase == "holding":
            if any(
                abs(self.actual[s][i] - self.last[s][i]) > hw.POSE_TOLERANCE_RAW
                for s in SIDES
                for i in range(7)
            ):
                raise RuntimeError("使能期间从臂偏离保持位置")
            if tick - self.held > 3:
                raise TimeoutError("夹爪使能超时")
            if grippers and tick - self.held >= 0.2:
                self.ramp = hw.HomeReturn(self.actual, self.home, tick)
                self.phase = "homing"
            return
        if not grippers:
            raise RuntimeError("夹爪失能")
        if self.phase == "homing":
            stamp = min(m.frames[mid][0] for m in self.outputs.values() for mid in hw.POSE)
            poses = self.ramp.advance(tick, self.actual, stamp)
            if poses is None:
                self.phase = "ready"
            else:
                self._send(poses)
                if self.ramp.goal_sent is None and self.ramp.elapsed >= self.ramp.duration:
                    self.ramp.goal_sent = time.time()
        elif any(
            abs(self.actual[s][i] - self.last[s][i]) > hw.AbsoluteTargets.max_lead_mdeg
            for s in SIDES
            for i in range(6)
        ):
            raise RuntimeError("关节跟踪误差过大")

    def _arm(self, status):
        if self.tick - self.started > 6:
            raise TimeoutError("从臂模式或使能超时")
        self.phase = "arming"
        if self.requested is None or not all(row[1] for row in status.values()):
            if self.enabled is not None:
                raise RuntimeError("使能过程中控制模式改变")
            if self.requested is None or self.tick - self.requested >= 0.2:
                for side in SIDES:
                    self._write(side, "MotionCtrl_2", 1, 1, self.hw.SPEED_RATIO, 0)
                self.requested = self.tick
            return
        if self.enabled is None:
            for side in SIDES:
                if not all(status[side][2]):
                    self._write(side, "EnableArm", 7)
            self.enabled = self.tick
            self.stable = None
        if not all(all(row[2]) for row in status.values()):
            return
        if self.stable is None:
            self.stable = self.tick
        elif self.tick - self.stable >= 0.4:
            # Some stations require a fresh position-mode frame after enable.
            for side in SIDES:
                self._write(side, "MotionCtrl_2", 1, 1, self.hw.SPEED_RATIO, 0)
            self._send(self.actual)
            self.phase, self.held = "holding", self.tick

    def execute(self, action, *, gripper_unit="binary"):
        if self.phase != "ready" or action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError("未完成回初始位或动作无效")
        poses = {}
        for n, side in enumerate(SIDES):
            target = action[n * 7 : n * 7 + 7]
            joints = tuple(round(math.degrees(float(x)) * 1000) for x in target[:6])
            limits, previous = self.limits[side], self.last[side]
            if gripper_unit == "mm" and 0 <= target[6] <= 85:
                lo, hi = limits[6]
                endpoint = min(hi, max(lo, round(float(target[6]) * 1000)))
            elif gripper_unit == "binary" and 0 <= target[6] <= 1:
                endpoint = limits[6][int(target[6] >= 0.5)]
            else:
                raise ValueError("夹爪预测超出约定范围")
            step = self.hw.GRIPPER_STEP_UM
            grip = min(previous[6] + step, max(previous[6] - step, endpoint))
            self._validate(side, (*joints, grip))
            for i, joint in enumerate(joints):
                if (
                    abs(joint - previous[i]) > self.hw.AbsoluteTargets.max_catch_up_step_mdeg
                    or abs(joint - self.actual[side][i]) > self.hw.AbsoluteTargets.max_lead_mdeg
                ):
                    raise RuntimeError(f"{side} J{i + 1} 预测与当前姿态偏差过大")
            poses[side] = (*joints, grip)
        self._send(poses)
