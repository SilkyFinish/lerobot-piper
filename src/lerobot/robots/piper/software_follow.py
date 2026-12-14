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

"""PiPER 5880 software teleoperation, adapted from Evo-RL HIL takeover.

The recorder owns the followers. Leader SDK access is confined to the
explicitly requested alignment worker. Otherwise both leaders are read-only.
"""

import fcntl
import math
import os
import socket
import struct
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from .evo_alignment import (
    HANDOVER_TIMEOUT_S,
    LEADER_INPUT_MARGIN_RAW,
    POSE_TOLERANCE,
    POSE_TOLERANCE_RAW,
    SIDES,
    LeaderAlignment,
    gripper_command,
    pose_limit_issue,
)

SERIALS = {
    "leftleader": "003500365746570A20383839",
    "rightleader": "004E002F5246571520393733",
    "leftfollower": "002100464C48570120373330",
    "rightfollower": "002500324C48570520373330",
}
TARGET = (0x155, 0x156, 0x157, 0x159)
POSE = (0x2A5, 0x2A6, 0x2A7, 0x2A8)
DRIVES = tuple(range(0x261, 0x267))
STATUS = 0x2A1
LEASE = 0.70
MAX_GAP = 0.18
# Teaching input plausibility bound only. The output range comes from station_limits.
MAX_LEADER_GRIPPER_TARGET_RAW = 100_000
MAX_JOINT_INPUT_STEP_MDEG = 30_000
SPARSE_JOINT_RANGE_MDEG = 12_000
MAX_GRIPPER_INPUT_STEP_UM = 35_000
GRIPPER_STEP_UM = 12_000  # per fresh control cycle, never per CAN frame
MAX_TRANSIENT_LAG_MDEG = 8_000
TRACKING_GRACE_S = 0.10
ROLE_QUIET_S = 0.30
ROLE_TIMEOUT_S = 3.0
SPEED_RATIO = 20
LOCK = "/tmp/evo-rl-piper-openpi.lock"
# Linux x86_64 SO_TIMESTAMPNS. Use the kernel receive time, never the drain time.
STAMP = getattr(socket, "SO_TIMESTAMPNS", 35)


class InhibitError(RuntimeError):
    pass


def verify_ports():
    for name, serial in SERIALS.items():
        path = Path("/sys/class/net") / name
        if (path / "device/../serial").read_text().strip() != serial:
            raise InhibitError(f"{name}: USB-CAN serial mismatch")
        if (path / "operstate").read_text().strip() != "up":
            raise InhibitError(f"{name}: link down")


def station_limits(side):
    from piper_sdk.piper_param.piper_param_manager import C_PiperParamManager

    param = C_PiperParamManager()
    limits = [
        tuple(round(math.degrees(v) * 1000) for v in param.GetJointLimitParam(f"j{i}")) for i in range(1, 7)
    ]
    if side == "left":
        limits[3] = (max(-97000, limits[3][0]), limits[3][1])
    limits.append(tuple(round(v * 1e6) for v in param.GetGripperRangeParam()))
    return limits


class Monitor:
    """Receive-only filtered socket. Never mirror mode, enable or teach messages."""

    def __init__(self, port, ids):
        self.port = port
        self.frames = {}
        self.packets = []
        self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            filters = b"".join(struct.pack("=II", i, 0xC00007FF) for i in ids)
            self.sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
            self.sock.setsockopt(socket.SOL_SOCKET, STAMP, 1)
            self.sock.bind((port,))
            self.sock.setblocking(False)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.sock.close()

    def read(self):
        self.packets.clear()
        for _ in range(1024):
            try:
                raw, anc, _, _addr = self.sock.recvmsg(16, 64)
            except BlockingIOError:
                return
            if len(raw) != 16 or raw[4] != 8:
                raise InhibitError(f"{self.port}: malformed CAN frame")
            stamp = next(
                (payload for level, opt, payload in anc if level == socket.SOL_SOCKET and opt == STAMP), None
            )
            if stamp is None:
                raise InhibitError(f"{self.port}: missing kernel timestamp")
            sec, ns = struct.unpack("@ll", stamp)
            msg = struct.unpack_from("=I", raw)[0]
            self.frames[msg] = (sec + ns * 1e-9, raw[8:])
            if msg in TARGET:
                self.packets.append((msg, self.frames[msg]))
        raise InhibitError(f"{self.port}: CAN backlog")


def position(frames, ids):
    joints = tuple(v for mid in ids[:3] for v in struct.unpack(">ii", frames[mid][1]))
    return (*joints, abs(struct.unpack_from(">i", frames[ids[3]][1])[0]))


def feedback(port, frames, now):
    for mid in (*POSE, STATUS, *DRIVES):
        if mid not in frames or not 0 <= now - frames[mid][0] <= (0.25 if mid in DRIVES else 0.10):
            raise InhibitError(f"{port}: stale RX {mid:#x}")
    if frames[POSE[3]][1][6] & 0x3F:
        raise InhibitError(f"{port}: gripper fault {frames[POSE[3]][1].hex()}")
    status = frames[STATUS][1]
    if status[0] not in (0, 1) or status[1] or status[3] not in (0, 2) or any(status[6:]):
        raise InhibitError(f"{port}: mode / teaching / fault {status.hex()}")
    drives = tuple(frames[m][1][5] for m in DRIVES)
    if any(v & 0xBF for v in drives):
        raise InhibitError(f"{port}: drive fault {drives}")
    return position(frames, POSE), status[:3] == bytes((1, 0, 1)), drives


class AbsoluteTargets:
    """Evo-RL _PassivePiperLeader semantics with kernel RX timestamps.

    Each channel has its own first-target check and freshness. Neither a pause
    nor a slow drive ever changes the absolute mapping.
    """

    joint_catch_up_deg_s = 75.0
    max_catch_up_step_mdeg = 2_500
    target_timeout_s = 0.5
    max_lead_mdeg = 5000
    stall_time_s = 0.50

    def __init__(self, limits):
        self.limits = limits
        self.targets = [None] * 7
        self.raw = [None] * 7
        self.samples = [None] * 7
        self.ramp_from = [None] * 6
        self.grip_start = None
        self.count = 0
        self.state = "waiting"
        self.pose = None
        self.progress = [None] * 6
        self.pending_refs = [[] for _ in range(6)]

    def start_following(self, seed, after):
        self.pose = list(seed)
        self.grip_start = seed[6]
        self.after = after
        self.last_action = after

    @property
    def unverified(self):
        return {i for i, target in enumerate(self.targets) if target is None}

    def _accept(self, axis, value, stamp, actual):
        """A bad teaching sample invalidates this axis, including any unfinished ramp."""
        low, high = self.limits[axis]
        prior = self.targets[axis]
        fresh = prior is not None and stamp - self.samples[axis] <= self.target_timeout_s
        self.raw[axis] = value
        self.samples[axis] = stamp
        if axis == 6:
            plausible = 0 <= value <= MAX_LEADER_GRIPPER_TARGET_RAW
        else:
            plausible = low - LEADER_INPUT_MARGIN_RAW <= value <= high + LEADER_INPUT_MARGIN_RAW
        # Compare executable values. Handle overtravel must not look like a jump.
        goal = min(high, max(low, value))
        if prior is None:
            continuous = abs(goal - actual) <= POSE_TOLERANCE_RAW
        elif axis == 6:
            reference = prior if fresh else actual
            continuous = abs(goal - reference) <= MAX_GRIPPER_INPUT_STEP_UM
        else:
            # Joint recovery after silence starts a new feedback-based ramp.
            continuous = not fresh or abs(goal - prior) <= MAX_JOINT_INPUT_STEP_MDEG
        if not plausible or not continuous:
            self.targets[axis] = None
            return False
        if not fresh:
            if axis < 6:
                self.ramp_from[axis] = actual
            else:
                self.grip_start = actual
        self.targets[axis] = goal
        return True

    def _joint_goal(self, i, actual, elapsed, now):
        previous = self.pose[i]
        target = self.targets[i]
        # A new leader sample is only a request. Re-enter the same Evo-RL
        # catch-up ramp used on takeover instead of committing an excessive step.
        # On reversal the follower may still be travelling toward a prior
        # reference. Bound the new command against those points as well as
        # measured feedback, without delaying axes which already arrived.
        pending = self.pending_refs[i]
        pending[:] = [
            (t, v, sign) for t, v, sign in pending if now - t <= MAX_GAP and (v - actual) * sign > 0
        ]
        positions = [actual, *(v for _, v, _ in pending)]
        lower = max(positions) - self.max_lead_mdeg
        upper = min(positions) + self.max_lead_mdeg
        goal = target
        start = self.ramp_from[i]
        if start is not None or not lower <= target <= upper:
            if start is None:
                start = previous
            step = min(self.max_catch_up_step_mdeg, round(self.joint_catch_up_deg_s * 1000 * elapsed))
            goal = start + max(-step, min(step, target - start))
            if not lower <= goal <= upper:
                goal = start
            self.ramp_from[i] = goal if goal != target else None

        if goal != previous and goal != actual:
            pending.append((now, goal, 1 if goal > actual else -1))
        return goal

    def _check_tracking(self, i, actual, goal, now):
        # A missing or rejected target cannot cancel a setpoint already sent.
        previous = self.pose[i]
        lag = previous - actual
        detail = f"J{i + 1} 上次指令 {previous / 1000:.2f}°，从臂反馈 {actual / 1000:.2f}°"
        if abs(lag) > self.max_lead_mdeg:
            raise InhibitError(f"{detail}，已发指令跟踪误差 {lag / 1000:+.2f}° 超过 5°")

        if abs(lag) < 2000 or lag * (goal - actual) <= 0 or abs(goal - actual) < 2000:
            self.progress[i] = None
            return
        progress = self.progress[i]
        direction = 1 if lag > 0 else -1
        if progress is None or progress[0] != direction or (actual - progress[1]) * direction >= 250:
            self.progress[i] = (direction, actual, now)
        elif now - progress[2] >= self.stall_time_s:
            raise InhibitError(f"{detail}，从臂持续 {self.stall_time_s:.2f} 秒未有效跟进")

    def plan(self, frames, actual, now, packets=None):
        elapsed = now - self.last_action
        if not 0 <= elapsed <= MAX_GAP:
            raise InhibitError("Control clock discontinuity")
        self.last_action = now
        prior_samples = self.samples.copy()
        accepted = False
        # Validate the first frame in the batch, even if it is superseded
        # before the camera tick. Do not lose a valid handover on fast inputs.
        if packets is None:
            packets = [(mid, frames[mid]) for mid in TARGET if mid in frames]
        for mid, (stamp, data) in packets:
            index = TARGET.index(mid)
            if stamp <= self.after or not 0 <= now - stamp <= 0.10:
                continue
            values = struct.unpack(">ii", data)
            if index == 3:
                values = (abs(values[0]),)
            for i, goal in enumerate(values, index * 2):
                if self.samples[i] is None or stamp > self.samples[i]:
                    accepted |= self._accept(i, goal, stamp, actual[i])
        self.count += int(accepted)
        active = [
            target is not None
            and now - stamp <= self.target_timeout_s
            # A lone large sample cannot drive a long ramp. Small, sparse joint
            # targets may still finish. Every gripper increment needs new input.
            and (
                stamp != prior_samples[i] or (i < 6 and abs(target - self.pose[i]) <= SPARSE_JOINT_RANGE_MDEG)
            )
            for i, (target, stamp) in enumerate(zip(self.targets, self.samples, strict=True))
        ]
        self.state = "tracking" if any(active) else "waiting"

        # JointCtrl always contains six axes. Only fill in silent axes when a
        # live joint moves. Otherwise the previous command is still in effect.
        goals = []
        send_joints = False
        for i, (low, high) in enumerate(self.limits[:6]):
            goal = self._joint_goal(i, actual[i], elapsed, now) if active[i] else actual[i]
            goals.append(min(high, max(low, goal)))
            send_joints |= active[i] and goals[i] != self.pose[i]
        for i, goal in enumerate(goals):
            self._check_tracking(i, actual[i], goal if send_joints else self.pose[i], now)
        if send_joints:
            # A silent joint may have been held at feedback by this group write.
            # Restart from what we just sent, never from a superseded ramp point.
            for i, goal in enumerate(goals):
                if not active[i]:
                    self.ramp_from[i] = goal
            self.pose[:6] = goals

        gripper = None
        if active[6]:
            # Use feedback on takeover or after a gap. Limit the final command,
            # even if the recorder drained multiple packets in this cycle.
            delta = self.targets[6] - self.grip_start
            width = self.grip_start + max(-GRIPPER_STEP_UM, min(GRIPPER_STEP_UM, delta))
            self.grip_start = width
            if width != self.pose[6]:
                gripper = self.pose[6] = width
        if send_joints or gripper is not None:
            return tuple(goals) if send_joints else None, gripper
        return None

    def display(self, now):
        return [
            self.raw[i] if t is not None and 0 <= now - t <= self.target_timeout_s else None
            for i, t in enumerate(self.samples)
        ]


def telemetry(leader, follower):
    error = [None if a is None or b is None else a - b for a, b in zip(leader, follower, strict=True)]
    return [[None if v is None else v / 1000 for v in row] for row in (leader, follower, error)]


def fresh_values(frames, ids, now, timeout):
    values = []
    for i, mid in enumerate(ids):
        when, data = frames.get(mid, (0, bytes(8)))
        pair = struct.unpack(">ii", data)
        unit = (abs(pair[0]),) if i == 3 else pair
        values.extend(unit if 0 <= now - when <= timeout else [None] * len(unit))
    return values


class Lease:
    """Only the initiating page may renew. A stale pulse cannot enable motion."""

    def __init__(self):
        self.lock = threading.Lock()
        self.token = None
        self.deadline = 0.0

    def claim(self, token):
        with self.lock:
            if not token or len(token) < 24 or self.token is not None:
                raise InhibitError("Control session unavailable")
            self.token = token
            self.confirmed = False
            self.deadline = time.monotonic() + LEASE

    def renew(self, token):
        with self.lock:
            now = time.monotonic()
            if not token or token != self.token or now >= self.deadline:
                return False
            self.confirmed = True
            self.deadline = now + LEASE
            return True

    def revoke(self):
        with self.lock:
            self.token = None
            self.deadline = 0.0

    def check(self, token, require_pulse=False):
        with self.lock:
            if not token or token != self.token or time.monotonic() >= self.deadline:
                raise InhibitError("Operator stopped following or heartbeat expired")

            if require_pulse and not self.confirmed:
                raise InhibitError("Waiting for operator heartbeat")


class HomeReturn:
    """Move the two followers from measured positions along a common smoothstep."""

    def __init__(self, start, goal, tick):
        self.goal = goal
        self.delta = {s: tuple(y - x for x, y in zip(start[s], goal, strict=True)) for s in SIDES}
        self.start = self.last = dict(start)
        # Smoothstep has a peak slope of 1.5. Cap references at 15 deg/s and 10 mm/s.
        self.duration = (
            max(
                4.0,
                max(
                    1.5 * abs(x) / (10000 if i == 6 else 15000)
                    for pose in self.delta.values()
                    for i, x in enumerate(pose)
                ),
            )
            if any(any(pose) for pose in self.delta.values())
            else 0.0
        )
        self.deadline = tick + self.duration + 5.0
        self.previous = tick
        self.elapsed = 0.0
        self.progress = {}
        self.goal_sent = None
        self.settled_since = None

    def advance(self, tick, actual, stamp):
        """Check both sides before either write. Return None only after fresh feedback at the preset."""
        self.elapsed += min(tick - self.previous, 0.05)
        self.previous = tick
        u = min(1.0, self.elapsed / self.duration) if self.duration else 1.0
        scale = u * u * (3.0 - 2.0 * u)
        command = {
            s: tuple(x + round(d * scale) for x, d in zip(self.start[s], self.delta[s], strict=True))
            for s in SIDES
        }
        at_home = True
        for side in SIDES:
            for i, x in enumerate(actual[side]):
                key = (side, i)
                lag = max(abs(self.last[side][i] - x), abs(command[side][i] - x))
                if lag > 5000:
                    self.fail(side, i, x, "跟踪偏差过大")
                # A small stationary residual is expected at the preset. Do not let
                # the 1.5-unit stall timer preempt the 2-unit settling window.
                remaining = abs(self.goal[i] - x)
                in_band = remaining <= POSE_TOLERANCE_RAW
                finishing = in_band and abs(command[side][i] - self.goal[i]) <= POSE_TOLERANCE_RAW
                if lag > 1500 and not finishing:
                    since, distance = self.progress.setdefault(key, (tick, remaining))
                    if distance - remaining >= 100:
                        self.progress[key] = (tick, remaining)
                    elif tick - since >= 0.40:
                        self.fail(side, i, x, "停滞")
                else:
                    self.progress.pop(key, None)
                at_home &= in_band
        if tick >= self.deadline:
            raise InhibitError("从臂回初始位超时，未收到连续稳定的初始位反馈")
        if not at_home:
            self.settled_since = None
        elif self.goal_sent is not None and stamp > self.goal_sent:
            if self.settled_since is None:
                self.settled_since = stamp
            elif stamp - self.settled_since >= 0.2:
                return None
        self.last = command
        return command

    @staticmethod
    def fail(side, index, value, reason):
        label = "左" if side == "left" else "右"
        axis, unit = ("夹爪", " mm") if index == 6 else (f"J{index + 1}", "°")
        raise InhibitError(f"{label}从臂 {axis} 回初始位{reason}，反馈 {value / 1000:.2f}{unit}")


def leader_buses_quiet(inputs, now, elapsed):
    """Wait without blocking the recorder. Silence alone never supplies a target."""
    pending = []
    for side in SIDES:
        packet = inputs[side].frames.get(STATUS)
        if packet is None:
            continue
        stamp, data = packet
        age = now - stamp  # Kernel receive timestamp, not the time we drained the socket.
        label = "左主臂" if side == "left" else "右主臂"
        if age < 0:
            raise InhibitError(f"{label} CAN 时间戳异常")
        if data[1] or any(data[6:]):
            raise InhibitError(f"{label} 切换时报告故障，0x2A1={data.hex()}")
        if age < ROLE_QUIET_S:
            pending.append(f"{label} 最近一帧距今 {age * 1000:.0f} ms，0x2A1={data.hex()}")
    if pending and elapsed >= ROLE_TIMEOUT_S:
        raise InhibitError(f"等待主臂停止发送反馈超过 {ROLE_TIMEOUT_S:g} 秒。{'。'.join(pending)}")
    return elapsed >= ROLE_QUIET_S and not pending


class Follow:
    """Station-specific, deliberately separate from passive BiPiper.connect()."""

    def __init__(self, robot, lease, token, home_pose):
        self.home_pose = tuple(home_pose)
        self.lease = lease
        self.token = token
        lease.check(token)
        self.phase = "checking"
        self.stack = ExitStack()
        self.started = self.previous = time.monotonic()
        self.mode_requested = {}
        self.enabling = set()
        self.last_drives = {}
        self.stable = None
        self.homing = None
        self.alignment = None
        self.hold = None
        self.actual = {}
        self.validated_at = 0.0
        self.handover_started = None
        self.ready_at = None
        self.lag_since = None
        self.arm = {}
        self.inputs = {}
        self.outputs = {}
        self.plans = {}
        try:
            verify_ports()
            fd = os.open(LOCK, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            self.stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for side in SIDES:
                arm = robot.arms[side].piper
                if arm.GetCanName() != side + "follower":
                    raise InhibitError(f"{side}: unexpected follower mapping")
                self.arm[side] = arm
                self.inputs[side] = Monitor(side + "leader", (*TARGET, *POSE, STATUS, *DRIVES))
                self.stack.callback(self.inputs[side].close)
                self.outputs[side] = Monitor(side + "follower", (*POSE, STATUS, *DRIVES, *TARGET))
                self.stack.callback(self.outputs[side].close)
                limits = station_limits(side)
                if (
                    len(self.home_pose) != 7
                    or len(limits) != 7
                    or any(
                        type(v) is not int or not lo <= v <= hi
                        for v, (lo, hi) in zip(self.home_pose, limits, strict=True)
                    )
                ):
                    raise InhibitError(f"{side}: 初始位配置无效或超出软件限位")
                self.plans[side] = AbsoluteTargets(limits)
        except BaseException:
            self.stack.close()
            raise

    def close(self):
        self.lease.revoke()
        if self.alignment is not None:
            self.alignment.join()
        self.stack.close()

    def info(self):
        now = time.time()
        phase = self.alignment.stage if self.phase == "sync" else self.phase
        rows = []
        blocked = []
        for s in SIDES:
            p = self.plans[s]
            if phase == "active":
                leader = p.display(now)
                blocked.append([i for i in sorted(p.unverified) if p.samples[i] is not None])
            else:
                leader = fresh_values(self.inputs[s].frames, POSE, now, 0.12)
                blocked.append([])
            rows.append(telemetry(leader, self.actual.get(s, [None] * 7)))
        return {
            "phase": phase,
            "tolerance": POSE_TOLERANCE,
            "handover_timeout_s": HANDOVER_TIMEOUT_S,
            "sides": [[self.plans[s].state, self.plans[s].count] for s in SIDES],
            "blocked": blocked,
            "rows": rows,
        }

    def confirm(self, token):
        self.lease.check(token, require_pulse=True)
        if self.phase != "sync":
            raise InhibitError("尚未完成回初始位和对齐")
        self.alignment.confirm()

    def guard(self):
        self.lease.check(self.token, require_pulse=True)
        if time.monotonic() - self.validated_at > 0.10:
            raise InhibitError("Follower feedback interrupted during alignment")

    def check_hold(self):
        for s in SIDES:
            for i, (x, y) in enumerate(zip(self.actual[s], self.hold[s], strict=True)):
                if abs(x - y) > POSE_TOLERANCE_RAW:
                    label = "左" if s == "left" else "右"
                    axis, unit = ("夹爪", " mm") if i == 6 else (f"J{i + 1}", "°")
                    raise InhibitError(
                        f"{label}从臂 {axis} 偏离对齐参考位，参考 {y / 1000:.2f}{unit}，"
                        f"反馈 {x / 1000:.2f}{unit}，偏差 {(x - y) / 1000:+.2f}{unit}"
                    )

    def write(self, side, method, *args):
        self.lease.check(self.token, require_pulse=True)
        if time.monotonic() - self.previous > 0.10:
            raise InhibitError("Control cycle exceeded deadline")
        getattr(self.arm[side], method)(*args)

    def write_gripper(self, side, width):
        value = gripper_command(width, self.plans[side].limits)
        self.write(side, "GripperCtrl", value, 500, 1, 0)

    def setup(self, state, tick):
        if tick - self.started > 6:
            raise InhibitError("CAN control or drive enable timeout")
        if any(any(m in out.frames for m in TARGET) for out in self.outputs.values()):
            raise InhibitError("Follower bus already receiving motion targets")
        if self.phase == "checking":
            for side in SIDES:
                _, _, drives = state[side]
                if any(drives) and not (all(drives) and state[side][1]):
                    raise InhibitError(f"{side}: unexpected drive state, check other controller")
            self.phase = "arming"
        for side in SIDES:
            _, mode, drives = state[side]
            if any(a and not b for a, b in zip(self.last_drives.get(side, drives), drives, strict=True)):
                raise InhibitError(f"{side}: drive lost enable")
            self.last_drives[side] = drives
            if side in self.enabling and not mode:
                raise InhibitError(f"{side}: mode changed during enable")
        if any(not state[s][1] or s not in self.mode_requested for s in SIDES):
            for side in SIDES:
                if tick - self.mode_requested.get(side, -10) >= 0.2:
                    self.write(side, "MotionCtrl_2", 1, 1, SPEED_RATIO, 0)
                    self.mode_requested[side] = tick
            return
        if not all(all(state[s][2]) for s in SIDES):
            for side in SIDES:
                if not all(state[side][2]) and side not in self.enabling:
                    self.write(side, "EnableArm", 7)
                    self.enabling.add(side)
            return
        if self.stable is None:
            for side in self.enabling:
                self.write(side, "MotionCtrl_2", 1, 1, SPEED_RATIO, 0)
            self.stable = tick
        elif tick - self.stable >= 0.4:
            self.hold = dict(self.actual)
            for side in SIDES:
                pose = self.hold[side]
                self.write(side, "JointCtrl", *pose[:6])
                self.write_gripper(side, pose[6])
            self.phase = "holding"
            self.held_at = tick

    def home_step(self, tick):
        ramp = self.homing
        stamp = min(out.frames[mid][0] for out in self.outputs.values() for mid in POSE)
        command = ramp.advance(tick, self.actual, stamp)
        if command is not None:
            for side, pose in command.items():
                self.write(side, "JointCtrl", *pose[:6])
                self.write_gripper(side, pose[6])
            if ramp.goal_sent is None and ramp.elapsed >= ramp.duration:
                ramp.goal_sent = time.time()
            return

        # The leaders use the same preset, never residual follower error.
        self.hold = dict.fromkeys(SIDES, self.home_pose)
        self.validated_at = tick
        self.guard()
        limits = {s: p.limits for s, p in self.plans.items()}
        self.alignment = LeaderAlignment(self.guard, lambda: self.actual, self.hold, limits)
        self.alignment.start()
        self.phase = "sync"

    def tracking_ready(self, tick, now):
        """Tolerate brief feedback lag without authorizing larger commands."""
        worst, side, index = max(
            (abs(self.plans[s].pose[i] - self.actual[s][i]), s, i) for s in SIDES for i in range(6)
        )
        if worst <= AbsoluteTargets.max_lead_mdeg:
            if self.lag_since is not None:
                # Ignore input that arrived before the first healthy feedback.
                for plan in self.plans.values():
                    plan.after = now
            self.lag_since = None
            return True
        if self.lag_since is None:
            self.lag_since = tick
        if worst > MAX_TRANSIENT_LAG_MDEG or tick - self.lag_since >= TRACKING_GRACE_S:
            label = "左" if side == "left" else "右"
            raise InhibitError(
                f"{label}从臂 J{index + 1} 跟踪误差 {worst / 1000:.2f}°，"
                f"超出指令跟随范围已持续 {tick - self.lag_since:.3f} 秒"
            )
        # Neither arm may advance. Drop queued input and require fresh local
        # re-engagement, while retaining the last issued pose and stall timers.
        for plan in self.plans.values():
            plan.after = plan.last_action = now
            plan.targets = [None] * 7
            plan.samples = [None] * 7
            plan.state = "lagging"
        return False

    def step(self):
        self.lease.check(self.token)
        tick = time.monotonic()
        if tick - self.previous > MAX_GAP:
            raise InhibitError("Sampling stalled")
        self.previous = tick
        for reader in (*self.inputs.values(), *self.outputs.values()):
            reader.read()
        now = time.time()
        if self.phase == "checking":
            if not leader_buses_quiet(self.inputs, now, tick - self.started):
                return
            # Retire only the transition history. New feedback still stops arming.
            for reader in self.inputs.values():
                reader.frames.pop(STATUS, None)
        state = {}
        for side in SIDES:
            if self.phase in ("arming", "holding", "homing") and STATUS in self.inputs[side].frames:
                raise InhibitError(f"{side}: unexpected follower feedback on leader bus")
            state[side] = feedback(side, self.outputs[side].frames, now)
            issue = pose_limit_issue(state[side][0], self.plans[side].limits)
            if issue:
                label = "左从臂" if side == "left" else "右从臂"
                raise InhibitError(f"{label} 位置越界。{issue}")
        self.actual = {s: state[s][0] for s in SIDES}
        if self.phase in ("checking", "arming"):
            self.setup(state, tick)
            return
        for side, (_, mode, drives) in state.items():
            if not mode or not all(drives):
                raise InhibitError(f"{side}: lost CAN mode or drive enable")
            if self.phase != "holding" and not self.outputs[side].frames[POSE[-1]][1][6] & 0x40:
                raise InhibitError(f"{side}: gripper lost enable")
        if self.phase == "homing":
            self.home_step(tick)
            return
        if self.phase != "active":
            self.check_hold()
            self.validated_at = tick
            grippers = {s: bool(self.outputs[s].frames[POSE[-1]][1][6] & 0x40) for s in SIDES}
            if self.phase == "holding":
                if not all(grippers.values()):
                    if tick - self.held_at > 3:
                        raise InhibitError(f"夹爪未确认使能 {grippers}")
                    for side in SIDES:
                        if not grippers[side]:
                            self.write_gripper(side, self.hold[side][6])
                    return
                if tick - self.held_at >= 0.2:
                    self.homing = HomeReturn(self.actual, self.home_pose, tick)
                    self.phase = "homing"
                return
            worker = self.alignment
            if worker.is_alive():
                return
            if worker.error:
                raise InhibitError(str(worker.error)) from worker.error
            if not worker.approved.is_set() or worker.returned_at is None:
                raise InhibitError("主臂未交还示教模式")
            # A late FC status restarts the quiet window, not the entire session.
            # The recorder keeps checking the lease, drive health and follower pose.
            if self.handover_started is None:
                self.handover_started = tick
            if not leader_buses_quiet(self.inputs, now, tick - self.handover_started):
                return
            # Admit both sides together. Ignore queued FC commands, socket echoes
            # and all targets stamped before the end of the transition.
            for side in SIDES:
                self.plans[side].start_following(self.actual[side], now)
            self.ready_at = now
            self.phase = "active"
            return
        for side in SIDES:
            if self.inputs[side].frames.get(STATUS, (0,))[0] > self.ready_at:
                raise InhibitError(f"{side}: 主臂角色异常")
        if not self.tracking_ready(tick, now):
            return
        commands = {}
        for side in SIDES:
            frames = self.inputs[side].frames
            try:
                commands[side] = self.plans[side].plan(
                    frames, self.actual[side], now, self.inputs[side].packets
                )
            except InhibitError as exc:
                label = "左臂" if side == "left" else "右臂"
                raise InhibitError(f"{label} {exc}") from exc
        for side, command in commands.items():
            if command is None:
                continue
            joints, gripper = command
            if joints is not None:
                self.write(side, "JointCtrl", *joints)
            if gripper is not None:
                self.write_gripper(side, gripper)
