# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Leader alignment adapted from Evo-RL's 5880 HIL takeover (Apache-2.0).

Source: utils/piper_alignment.py, utils/piper_control.py and
deployment/openpi_jax/rlt_takeover.py at the lab workstation. Adaptations:
interruptible SDK calls, bounded ramps, no missing-gripper fallback, a separate
browser confirmation, and isolation from the policy stack.
"""

import logging
import socket
import struct
import threading
import time
from contextlib import ExitStack
from typing import NamedTuple

logger = logging.getLogger(__name__)
_MODE_STABLE_S = 0.4
_MODE_RETRY_S = 0.20
PIPER_ROLE_FOLLOWER = 0xFC
PIPER_ROLE_LEADER = 0xFA
FEEDBACK = (0x2A5, 0x2A6, 0x2A7, 0x2A8)
SIDES = ("left", "right")
POSE_TOLERANCE = 2.0  # degrees, or mm for grippers
POSE_TOLERANCE_RAW = round(POSE_TOLERANCE * 1000)
_MEASURED_MARGIN_RAW = 3000
LEADER_INPUT_MARGIN_RAW = 5000  # For incoming teaching data only, never for output.
_RECHECK_INTERVAL = 0.025
_RECHECK_BUDGET = 0.30
_RECHECK_SAMPLES = 5
_RECOVERY_SAMPLES = 3


def set_piper_role(arm, role):
    arm.MasterSlaveConfig(role, 0, 0, 0)


def _listen(port, ids):
    sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    try:
        filters = b"".join(struct.pack("=II", i, 0xC00007FF) for i in ids)
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
        sock.bind((port,))
    except BaseException:
        sock.close()
        raise
    return sock


def _read_pose(sock, ids, timeout=2.0):
    deadline = time.monotonic() + timeout
    pairs = {}
    while len(pairs) < len(ids):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sock.settimeout(remaining)
        try:
            frame = sock.recv(16)
        except TimeoutError:
            break
        can_id, dlc = struct.unpack_from("=IB", frame)
        if dlc == 8 and can_id in ids:
            pairs[can_id] = struct.unpack_from(">ii", frame, 8)
    if len(pairs) != len(ids):
        missing = ", ".join(f"0x{i:03X}" for i in ids if i not in pairs)
        raise TimeoutError(f"{timeout:g} 秒内收到 {len(pairs)}/{len(ids)} 类位置反馈，缺少 {missing}")
    joints = tuple(v for i in ids[:3] for v in pairs[i])
    return joints if len(ids) == 3 else joints + (abs(pairs[ids[3]][0]),)


def enter_output_standby(arm, timeout, guard):
    """Switch roles without a motion target, then verify fresh standby status frames."""
    port = arm.GetCanName()
    guard()
    arm.MotionCtrl_2(0, 1, 0, 0)
    guard()
    set_piper_role(arm, PIPER_ROLE_FOLLOWER)
    arm.MotionCtrl_2(0, 1, 0, 0)
    # The 5880 trace starts healthy, then reports joint communication faults at
    # 0.72–0.81 s. Observe past that transition AND require a continuous healthy run.
    switched = time.monotonic()
    deadline = switched + timeout
    stable_since = last_received = None
    status = b""
    with _listen(port, (0x2A1,)) as sock:
        while (remaining := deadline - time.monotonic()) > 0:
            guard()
            sock.settimeout(min(0.1, remaining))
            try:
                frame = sock.recv(16)
            except TimeoutError:
                continue
            now = time.monotonic()
            if len(frame) != 16 or frame[4] != 8:
                raise RuntimeError(f"{port}: malformed 0x2A1 during role switch")
            status = frame[8:]
            mode, arm_status, _, teach = status[:4]
            error = int.from_bytes(status[6:], "big")
            transient = mode == 0 and teach == 0 and arm_status == 5 and (error & ~0x3F) == 0
            if (arm_status or error) and not transient:
                raise RuntimeError(f"{port}: fault during role switch, 0x2A1={status.hex()}")
            if (mode, arm_status, teach, error) != (0, 0, 0, 0):
                stable_since = None
            else:
                if stable_since is None or now - last_received > 0.05:
                    stable_since = now
                if now - switched >= 1.0 and now - stable_since >= 0.25:
                    return
            last_received = now
    detail = status.hex() if status else "no fresh frame"
    raise RuntimeError(f"{port}: output role did not settle in standby within {timeout:g}s, 0x2A1={detail}")


def activate_leader_joint_control(arm, request_mode, timeout, guard):
    """Keep the standby seed latched until CAN mode and all six drives acknowledge."""
    port = arm.GetCanName()
    drive_ids = range(0x261, 0x267)
    deadline = time.monotonic() + timeout
    request_mode()
    requested_at = time.monotonic()
    enable_sent = False
    stable_since = last_ready_status = None
    status = b""
    enabled_at = {}
    with _listen(port, (0x2A1, *drive_ids)) as sock:
        while (remaining := deadline - time.monotonic()) > 0:
            guard()
            sock.settimeout(min(0.1, remaining))
            try:
                frame = sock.recv(16)
            except TimeoutError:
                continue
            if len(frame) != 16 or frame[4] != 8:
                raise RuntimeError(f"{port}: malformed CAN frame during leader activation")
            can_id = struct.unpack_from("=I", frame)[0]
            now = time.monotonic()
            if can_id in drive_ids:
                code = frame[13]
                if code & 0xBF:
                    raise RuntimeError(f"{port}: leader J{can_id - 0x260} drive fault={code:#04x}")
                if enable_sent and code & 0x40:
                    enabled_at[can_id] = now
                else:
                    enabled_at.pop(can_id, None)
                    stable_since = None
                continue
            status = frame[8:]
            mode, fault, move, teaching = status[:4]
            error = int.from_bytes(status[6:], "big")
            # The measured FC transition can briefly report a standby-only joint comm fault.
            standby_comm = (mode, fault, teaching) == (0, 5, 0) and (error & ~0x3F) == 0
            if (fault or error) and not standby_comm:
                detail = ""
                if fault == 5 and status[7] & 0x3F:
                    joints = [f"J{i + 1}" for i in range(6) if status[7] & (1 << i)]
                    detail = f", joint communication fault: {', '.join(joints)}"
                raise RuntimeError(f"{port}: fault during leader activation, 0x2A1={status.hex()}{detail}")
            if (mode, fault, move, teaching, error) != (1, 0, 1, 0, 0):
                stable_since = last_ready_status = None
                enabled_at.clear()
                if (
                    mode in (0, 1)
                    and not (fault or error or teaching)
                    and now - requested_at >= _MODE_RETRY_S
                ):
                    request_mode()
                    requested_at = now
                continue
            if not enable_sent:
                guard()
                arm.EnableArm(7)
                enable_sent = True
                continue
            if len(enabled_at) < 6 or now - min(enabled_at.values()) > 0.1:
                stable_since = None
            elif stable_since is None or now - last_ready_status > 0.05:
                stable_since = now
            elif now - stable_since >= _MODE_STABLE_S:
                return
            last_ready_status = now
    latest = status.hex() or "missing"
    recent = sorted(i - 0x260 for i, t in enabled_at.items() if time.monotonic() - t <= 0.1)
    raise RuntimeError(
        f"{port}: leader activation timed out, 0x2A1={latest}, "
        f"enable_sent={enable_sent}, recently enabled joints={recent}"
    )


class PiperTeachingModeError(RuntimeError):
    """The operator took a follower into manual teaching during policy execution."""

    def __init__(self, port):
        super().__init__(f"{port}: teaching mode (0x2A1 ctrl_mode=0x02)")
        self.detected_at = time.monotonic()


class _PolicyState(NamedTuple):
    mode: int
    move_mode: int
    enabled: bool
    teach_status: int
    arm_status: int


def _cached_policy_state(arm):
    packet = arm.GetArmStatus()
    status = packet.arm_status
    mode, move_mode = int(status.ctrl_mode), int(status.mode_feed)
    drives = arm.GetArmLowSpdInfoMsgs()
    now = time.time()
    if any(not 0 <= now - msg.time_stamp < 0.3 for msg in (packet, drives)):
        raise RuntimeError(f"{arm.GetCanName()}: missing fresh mode or drive feedback")
    arm_status = int(status.arm_status)
    if status.err_code or (arm_status and not (mode == 2 and arm_status in (0x0B, 0x0C, 0x0D))):
        raise RuntimeError(
            f"{arm.GetCanName()}: 0x2A1 ctrl_mode={mode:#04x}, "
            f"arm_status={arm_status:#04x}, mode_feed={move_mode:#04x}, "
            f"err_code={status.err_code:#06x}; stopping policy commands"
        )
    enabled = True
    for joint in range(1, 7):
        code = getattr(drives, f"motor_{joint}").foc_status_code
        if code & 0xBF:
            raise RuntimeError(
                f"{arm.GetCanName()}: J{joint} {0x260 + joint:#05x}={code:#04x}; stopping policy commands"
            )
        enabled = enabled and bool(code & 0x40)
    return _PolicyState(mode, move_mode, enabled, int(status.teach_status), arm_status)


def check_cached_follower_status(arm):
    """Check both the control mode and drives before issuing policy targets."""
    state = _cached_policy_state(arm)
    if state.mode == 2:
        raise PiperTeachingModeError(arm.GetCanName())
    if (state.mode, state.move_mode) != (1, 1) or not state.enabled:
        raise RuntimeError(
            f"{arm.GetCanName()}: ctrl_mode={state.mode:#04x}, mode_feed={state.move_mode:#04x}, "
            f"drives_enabled={state.enabled}; stopping policy commands"
        )


def pose_matches(measured, target):
    return (
        bool(target)
        and measured.keys() == target.keys()
        and all(abs(measured[k] - v) <= POSE_TOLERANCE for k, v in target.items())
    )


def drive_leaders_to_pose(teleop, goal, follower_pose, fps, cancelled):
    """Actuate both leaders, then verify two independent complete position samples."""
    complete = False
    try:
        start = teleop.prepare_alignment(goal)
        if cancelled():
            return False
        if not pose_matches(follower_pose(), goal):
            raise RuntimeError("从臂偏离保持位置，已中止主臂自动对齐。")
        start.update(teleop.activate_alignment(cancelled))
        if cancelled():
            return False
        # Start the ramp clock only after both activation handshakes.
        teleop.stage = "aligning"
        began = time.monotonic()
        # Keep Evo's three-second interpolation, lengthening long transfers.
        duration = max(3.0, max(abs(v - start[k]) / (20 if k[1] == 6 else 30) for k, v in goal.items()))
        deadline = began + duration + 5.0
        next_hold_check = began
        settled = 0
        measured = {}
        while time.monotonic() < deadline:
            if cancelled():
                return False
            tick = time.monotonic()
            if tick >= next_hold_check:
                if not pose_matches(follower_pose(), goal):
                    raise RuntimeError("从臂偏离保持位置，已中止主臂自动对齐。")
                next_hold_check = tick + 0.3
                if cancelled():
                    return False
            fraction = min((tick - began) / duration, 1.0)
            command = {k: start[k] + fraction * (v - start[k]) for k, v in goal.items()}
            teleop.send_feedback(command)
            if fraction >= 1.0:
                measured = teleop.alignment_feedback()
                settled = settled + 1 if pose_matches(measured, goal) else 0
                if settled == 2 and not cancelled():
                    complete = True
                    return True
            time.sleep(max(0.0, 1 / fps - (time.monotonic() - tick)))
        missing = sorted(goal.keys() - measured.keys())
        errors = {k: round(measured[k] - goal[k], 2) for k in measured.keys() & goal.keys()}
        raise RuntimeError(f"主臂自动对齐超时，缺少位置反馈 {missing}，各轴偏差（度/mm）{errors}")
    finally:
        if not complete:
            teleop.stop_alignment()


def pose_map(poses):
    return {(s, i): v / 1000 for s in SIDES for i, v in enumerate(poses[s])}


def gripper_command(width, limits):
    """Bound every SDK gripper command, even when SDK clamping is disabled."""
    low, high = limits[6]
    return min(high, max(low, width))


def pose_limit_issue(values, limits, *, leader=False):
    """Report every outlier using the unrounded feedback, not a clipped command."""
    errors = []
    for i, (value, (lo, hi)) in enumerate(zip(values, limits, strict=True)):
        # The teaching handle can report slightly beyond the nominal stroke.
        margin = LEADER_INPUT_MARGIN_RAW if leader and i == 6 else _MEASURED_MARGIN_RAW
        lower = lo - margin
        upper = hi + margin
        if not lower <= value <= upper:
            axis, unit = ("夹爪", " mm") if i == 6 else (f"J{i + 1}", "°")
            errors.append(
                f"{axis} 实测 {value / 1000:.3f}{unit}，"
                f"软件限位 [{lo / 1000:.3f}, {hi / 1000:.3f}]{unit}，"
                f"反馈允许范围 [{lower / 1000:.3f}, {upper / 1000:.3f}]{unit}"
            )
    return "、".join(errors)


def read_leader(port):
    with _listen(port, FEEDBACK) as sock:
        return _read_pose(sock, FEEDBACK, timeout=0.20)


def connect_leader(port):
    from piper_sdk import C_PiperInterface_V2

    arm = C_PiperInterface_V2(can_name=port)
    if arm.GetCanName() != port:
        raise RuntimeError(f"{port}: unexpected SDK mapping")
    arm.ConnectPort(piper_init=False)
    return arm


class LeaderAlignment(threading.Thread):
    """One owner of both leader SDK handles. The recorder keeps watching followers."""

    def __init__(self, guard, actual, goal, limits):
        super().__init__(name="piper-align")
        self.guard = guard
        self.actual = actual
        self.goal = pose_map(goal)
        self.limits = limits
        self.arms = {}
        self.touched = set()
        self.last_mode = {}
        self.stage = "standby"
        self.approved = threading.Event()
        self.error = None
        self.returned_at = None

    def confirm(self):
        if self.stage != "aligned" or self.approved.is_set():
            raise RuntimeError("尚未完成主从对齐")
        self.guard()
        self.approved.set()

    def cancelled(self):
        self.guard()
        return False

    def follower_pose(self):
        self.guard()
        return pose_map(self.actual())

    def _read(self, side):
        self.guard()
        port = side + "leader"
        values = read_leader(port)
        self.guard()
        limits = self.limits[side]
        issue = pose_limit_issue(values, limits, leader=True)
        if not issue:
            return values

        # The alignment thread is the sole leader command writer. Stay read-only
        # here, including during activation. Each read opens a fresh CAN socket.
        label = "左主臂" if side == "left" else "右主臂"
        stage = {
            "standby": "切换后",
            "enabling": "使能前",
            "aligning": "初始位核验",
            "aligned": "接管前",
            "handover": "接管时",
        }.get(self.stage, self.stage)
        context = f"{label}（{port}，{stage}）"
        logger.warning("%s 暂停下发并复核位置。%s", context, issue)
        deadline = time.monotonic() + _RECHECK_BUDGET
        stable = []
        for _ in range(_RECHECK_SAMPLES):
            self.guard()
            if time.monotonic() + _RECHECK_INTERVAL >= deadline:
                break
            time.sleep(_RECHECK_INTERVAL)
            self.guard()
            try:
                values = read_leader(port)
            except TimeoutError as exc:
                raise RuntimeError(f"{context} 位置越界后复核超时。{issue}。{exc}") from exc
            self.guard()
            if time.monotonic() >= deadline:
                break
            problem = pose_limit_issue(values, limits, leader=True)
            if problem:
                issue = problem
                stable.clear()
                continue
            stable.append(values)
            # No axis may span more than the handover tolerance in this window.
            if len(stable) == _RECOVERY_SAMPLES:
                if all(max(axis) - min(axis) <= POSE_TOLERANCE_RAW for axis in zip(*stable, strict=True)):
                    logger.info("%s 已连续收到 %d 组稳定且未越界的新反馈", context, len(stable))
                    return values
                stable.pop(0)
        raise RuntimeError(f"{context} 检测到越界，复核未通过。最近一次越界为 {issue}")

    def alignment_feedback(self):
        return pose_map({s: self._read(s) for s in SIDES})

    def prepare_alignment(self, goal):
        for side in SIDES:
            self.guard()
            self.touched.add(side)
            enter_output_standby(self.arms[side], 3.0, self.guard)
        return self.alignment_feedback()

    def request_mode(self, side):
        self.guard()
        self.arms[side].MotionCtrl_2(1, 1, 80, 0)
        self.last_mode[side] = time.monotonic()

    def activate_alignment(self, cancelled):
        self.stage = "enabling"
        seed = {}
        for s in SIDES:
            arm = self.arms[s]
            seed[s] = self._read(s)
            self.guard()
            # Latch the measured position BEFORE enabling, never the remote goal.
            arm.JointCtrl(*seed[s][:6])
            activate_leader_joint_control(arm, lambda side=s: self.request_mode(side), 3.0, self.guard)
        return pose_map(seed)

    def send_feedback(self, command):
        for side in SIDES:
            check_cached_follower_status(self.arms[side])
        for side in SIDES:
            if time.monotonic() - self.last_mode[side] >= 1.0:
                self.request_mode(side)
            arm = self.arms[side]
            goal = [round(command[side, i] * 1000) for i in range(7)]
            self.guard()
            arm.JointCtrl(*goal[:6])
            self.guard()
            arm.GripperCtrl(gripper_command(goal[6], self.limits[side]), 500, 1, 0)

    def stop_alignment(self):
        # No further position/enable calls on stop, even if one side failed.
        failed = []
        for side in SIDES:
            if side not in self.touched:
                continue
            try:
                self.arms[side].MotionCtrl_2(0, 1, 0, 0)
                set_piper_role(self.arms[side], PIPER_ROLE_LEADER)
                self.touched.remove(side)
            except Exception:
                logger.exception("Unable to restore %s teaching role", side)
                failed.append(side)
        if failed:
            raise RuntimeError(f"主臂角色恢复失败，停止使用并现场检查 {failed}")

    def verify_handover(self):
        measured = self.alignment_feedback()
        follower = self.follower_pose()
        if not pose_matches(measured, follower) or not pose_matches(follower, self.goal):
            raise RuntimeError("确认时位置已变化，请重新对齐")

    def run(self):
        try:
            with ExitStack() as stack:
                for s in SIDES:
                    self.guard()
                    self.arms[s] = connect_leader(s + "leader")
                    stack.callback(self.arms[s].DisconnectPort)
                try:
                    if not drive_leaders_to_pose(self, self.goal, self.follower_pose, 30, self.cancelled):
                        raise RuntimeError("主臂对齐取消")
                    self.verify_handover()
                    self.stage = "aligned"
                    deadline = time.monotonic() + 45
                    while not self.approved.wait(1 / 30):
                        if time.monotonic() > deadline:
                            raise RuntimeError("对齐等待超时，已取消接管")
                        self.send_feedback(self.goal)
                    self.stage = "handover"
                    self.verify_handover()
                finally:
                    self.stop_alignment()
                self.returned_at = time.time()
                if not pose_matches(self.follower_pose(), self.goal):
                    raise RuntimeError("主臂切换后从臂位置改变")
        except Exception as exc:
            self.error = exc
