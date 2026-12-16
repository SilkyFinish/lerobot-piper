"""Offline tests. No hardware SDK or real CAN device is opened."""

import struct
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lerobot.robots.piper import software_follow as sf

TOKEN = "a" * 32
ZERO = (0, 0, 0, 0, 0, 0, 0)
BOUNDS = [(-90000, 90000)] * 6 + [(0, 70000)]


def frames(ids, now, pose=ZERO):
    data = struct.pack(">8i", *pose, 0)
    return {k: (now, data[i * 8 : i * 8 + 8]) for i, k in enumerate(ids)}


def test_absolute_joint_and_gripper():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1.0)
    actual = ZERO
    for k in range(31):
        now = 1.01 + k / 30
        goal = (round(k * 40000 / 30), round(k * 10000 / 30), 0, 0, 0, 0, round(k * 40000 / 30))
        cmd = p.plan(frames(sf.TARGET, now, goal), actual, now)
        if k:
            assert cmd == (goal[:6], goal[6])
        actual = goal
    assert p.pose == [40000, 10000, 0, 0, 0, 0, 40000]


def test_sparse_inputs_no_reanchor_or_stale_replay():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    assert p.plan({0x155: (1.01, bytes(8))}, ZERO, 1.01) is None
    for k in range(1, 9):
        assert p.plan({}, ZERO, 1.01 + k / 10) is None
    assert p.state == "waiting"
    target = {0x155: (1.84, struct.pack(">ii", 10000, 0))}
    pos = ZERO
    for k in range(9):
        ret = p.plan(target, pos, 1.84 + k / 30)
        if ret:
            assert 0 < ret[0][0] - pos[0] <= 2500
            pos = (*ret[0], 0)
    assert pos[0] == 10000
    assert p.unverified == set(range(2, 7))


def test_first_target_is_per_axis_and_not_a_new_zero():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    assert p.plan(frames(sf.TARGET, 0.999), ZERO, 1.02) is None
    assert p.unverified == set(range(7))
    cmd = p.plan(frames(sf.TARGET, 1.03, (8000, 1000, 0, 0, 0, 0, 24000)), ZERO, 1.03)
    assert p.unverified == {0, 6}
    # Only 10 ms elapsed since the last input cycle, so catch-up is 0.75 degree.
    assert cmd == ((0, 750, 0, 0, 0, 0), None)
    cmd = p.plan(frames(sf.TARGET, 1.06, (1000, 1000, 0, 0, 0, 0, 1000)), ZERO, 1.06)
    assert cmd == ((1000, 1000, 0, 0, 0, 0), 1000)
    assert not p.unverified
    cmd = p.plan(frames(sf.TARGET, 1.09, (31001, *ZERO[1:])), ZERO, 1.09)
    assert cmd == (ZERO[:6], 0)
    assert p.unverified == {0}
    assert p.targets[0] is None


def test_clamp_and_telemetry():
    p = sf.AbsoluteTargets([(-90000, 90000)] * 6 + [(0, 70000)])
    seed = (*ZERO[:6], 69000)
    p.start_following(seed, 1)
    cmd = p.plan({0x159: (1.03, struct.pack(">ii", -71000, 0))}, seed, 1.03)
    assert cmd == (None, 70000)
    rows = sf.telemetry(p.display(1.05), seed)
    assert rows[0][6] == 71 and rows[1][6] == 69 and rows[2][6] == 2
    assert p.display(1.6) == [None] * 7


def status(now, enabled=0, mode=0):
    data = frames(sf.POSE, now)
    data[sf.POSE[-1]] = (now, bytes([0] * 6 + [enabled, 0]))
    for mid in sf.DRIVES:
        data[mid] = (now, bytes([0] * 5 + [enabled, 0, 0]))
    data[sf.STATUS] = (now, bytes([mode, 0, mode, 0, 0, 0, 0, 0]))
    return data


def test_feedback():
    data = status(3)
    with pytest.raises(sf.InhibitError, match="stale"):
        sf.feedback("left", data, 3.3)
    data[sf.DRIVES[2]] = (3, bytes([0] * 5 + [2, 0, 0]))
    with pytest.raises(sf.InhibitError, match="fault"):
        sf.feedback("left", data, 3)


def test_dual_follow(tmp_path, monkeypatch):
    clock = [10.0]

    def now():
        return clock[0]

    monkeypatch.setattr(sf, "time", SimpleNamespace(time=now, monotonic=now))
    monkeypatch.setattr(sf, "LOCK", tmp_path / "test.lock")
    monkeypatch.setattr(sf, "verify_ports", lambda: None)
    monkeypatch.setattr(sf, "station_limits", lambda _: BOUNDS)
    monkeypatch.setattr(sf, "Monitor", lambda *args: MagicMock(frames={}, packets=None))
    arms = {s: MagicMock() for s in sf.SIDES}
    for side in sf.SIDES:
        arms[side].piper.GetCanName.return_value = side + "follower"
    bot = SimpleNamespace(arms=arms)

    class Alignment:
        stage = "aligned"
        approved = None
        error = None

        def __init__(self, *args):
            self.approved = MagicMock()
            self.approved.is_set.return_value = False

        def start(self):
            pass

        def confirm(self):
            self.returned_at = now()
            self.approved.is_set.return_value = True
            self.stage = "handover"

        def is_alive(self):
            return not self.approved.is_set()

        def join(self):
            pass

    monkeypatch.setattr(sf, "LeaderAlignment", Alignment)
    lease = sf.Lease()
    lease.claim(TOKEN)
    assert not lease.renew("wrong")
    follow = sf.Follow(bot, lease, TOKEN, ZERO)

    def tick(mode=0, enable=0, delta=0):
        clock[0] += 0.05
        assert lease.renew(TOKEN)
        for side, n in zip(sf.SIDES, (delta, -delta), strict=True):
            follow.outputs[side].frames = status(now(), enable, mode)
            follow.inputs[side].frames = frames(sf.TARGET, now(), (n, *ZERO[1:]))
        follow.step()

    try:
        for _ in range(5):
            tick()
        left, right = (arms[s].piper for s in sf.SIDES)
        left.MotionCtrl_2.assert_not_called()
        tick()
        left.MotionCtrl_2.assert_called_once_with(1, 1, 20, 0)
        left.EnableArm.assert_not_called()
        tick(1)
        right.EnableArm.assert_called_once_with(7)
        for _ in range(26):
            tick(1, 64)
        assert follow.info()["phase"] == "aligned"
        left.JointCtrl.assert_called_with(*ZERO[:6])
        follow.confirm(TOKEN)
        for _ in range(11):
            tick(1, 64)
        assert follow.phase == "active"
        left.JointCtrl.reset_mock()
        right.JointCtrl.reset_mock()
        tick(1, 64, 300)
        left.JointCtrl.assert_called_once_with(300, 0, 0, 0, 0, 0)
        right.JointCtrl.assert_called_once_with(-300, 0, 0, 0, 0, 0)
        # One gripper input is bogus. Keep both joint streams active, but
        # never forward the rejected opening or end the operator session.
        left.GripperCtrl.reset_mock()
        clock[0] += 0.05
        for side, n in zip(sf.SIDES, (600, -600), strict=True):
            follow.outputs[side].frames = status(now(), 64, 1)
            width = 120000 if side == "left" else 800
            follow.inputs[side].frames = frames(sf.TARGET, now(), (n, *ZERO[1:6], width))
        follow.step()
        assert follow.info()["blocked"] == [[6], []]
        left.GripperCtrl.assert_not_called()
        right.GripperCtrl.assert_called_with(800, 500, 1, 0)
        left.JointCtrl.assert_called_with(600, 0, 0, 0, 0, 0)
        right.JointCtrl.assert_called_with(-600, 0, 0, 0, 0, 0)
        left.JointCtrl.reset_mock()
        right.JointCtrl.reset_mock()
        # Feedback lag on the right must freeze BOTH sides before planning.
        right.GripperCtrl.reset_mock()
        clock[0] += 0.03
        for side in sf.SIDES:
            follow.outputs[side].frames = status(now(), 64, 1)
            follow.inputs[side].frames = frames(sf.TARGET, now(), (1500, *ZERO[1:6], 1500))
        follow.outputs["right"].frames[0x2A5] = (now(), struct.pack(">ii", 5600, 0))
        follow.step()
        assert all(p.state == "lagging" for p in follow.plans.values())
        tick(1, 64, 1500)  # The recovery cycle still contains queued targets.
        for arm in (left, right):
            arm.JointCtrl.assert_not_called()
            arm.GripperCtrl.assert_not_called()
        tick(1, 64, 900)
        left.JointCtrl.assert_called_once_with(900, 0, 0, 0, 0, 0)
        right.JointCtrl.assert_called_once_with(-900, 0, 0, 0, 0, 0)
        left.JointCtrl.reset_mock()
        right.JointCtrl.reset_mock()
        with pytest.raises(sf.InhibitError, match="lost CAN"):
            tick(1, 0, 900)
        left.JointCtrl.assert_not_called()
        right.JointCtrl.assert_not_called()
        clock[0] += 1
        assert not lease.renew(TOKEN)
        with pytest.raises(sf.InhibitError, match="heartbeat"):
            follow.step()
    finally:
        follow.close()
    assert not lease.renew(TOKEN)


@pytest.mark.parametrize("op", ["home_preset", "home_joint_zero"])
def test_control_api(tmp_path, op):
    from fastapi.testclient import TestClient

    from scripts.mem_collect import HOME_POSE, Recorder, create_app

    rec = Recorder(tmp_path)
    rec.mode = "ready"
    rec.jpg = "preview"
    rec.publish()
    token = TOKEN
    # Do not enter the lifespan context. Commands stay queued without a worker.
    client = TestClient(create_app(rec), base_url="http://127.0.0.1:8765")

    def post(op, confirmed=False, key=token, home=HOME_POSE):
        return client.post(
            "/control",
            json={"op": op, "version": 0, "token": key, "confirmed": confirmed, "home_pose": home},
            headers={"Origin": "http://127.0.0.1:8765"},
        ).status_code

    try:
        assert post("follow") == 409
        assert post("follow", True, "") == 409
        assert post("follow", True) == 409
        assert post("align", True) == 409
        assert post("home_zero", True) == 409
        targets = client.get("/status").json()["home_targets"]
        joint_zero = [0] * 6 + [HOME_POSE[6]]
        assert targets == {"home_preset": list(HOME_POSE), "home_joint_zero": joint_zero}
        assert post("home_zero", True, home=joint_zero) == 409
        assert post("home_preset", True, home=joint_zero) == 409
        assert post("home_joint_zero", True, home=HOME_POSE) == 409
        assert post(op, True, home=ZERO) == 409
        assert post(op, False, home=targets[op]) == 409
        assert post(op, True, "", targets[op]) == 409
        assert rec.commands.empty()
        assert post(op, True, home=targets[op]) == 202
        assert post("pulse", key="b" * 32) == 409
        assert post("pulse") == 202
        assert token not in client.get("/status").text
        assert post("halt") == 202
        assert post("pulse") == 409
        rec.handle(rec.commands.get_nowait())
        assert rec.follow is None
        assert rec.view["message"]
    finally:
        client.close()


def test_silent_gripper():
    plan = sf.AbsoluteTargets(BOUNDS)
    plan.start_following(ZERO, 2.99)
    assert plan.plan({0x155: (3.0, bytes(8))}, ZERO, 3) is None
    packet = struct.pack(">ii", -150, 100)
    assert plan.plan({0x155: (3.03, packet)}, ZERO, 3.04) == ((-150, 100, 0, 0, 0, 0), None)
    assert plan.plan({0x159: (3.1, bytes(8))}, ZERO, 3.1) is None
    assert plan.plan({0x159: (3.13, packet)}, ZERO, 3.13) == (None, 150)


def test_first_pulse_required():
    lease = sf.Lease()
    lease.claim(TOKEN)
    with pytest.raises(sf.InhibitError, match="heartbeat"):
        lease.check(TOKEN, require_pulse=True)
    assert lease.renew(TOKEN)
    lease.check(TOKEN, require_pulse=True)
    lease.revoke()
    assert not lease.renew(TOKEN)


def test_alignment_cancel_restores_both_roles(monkeypatch):
    from lerobot.robots.piper import evo_alignment as evo

    arms = {s + "leader": MagicMock() for s in sf.SIDES}
    measured = dict.fromkeys(sf.SIDES, ZERO)
    limits = dict.fromkeys(sf.SIDES, BOUNDS)

    def standby(arm, timeout, guard):
        guard()
        arm.MasterSlaveConfig(0xFC, 0, 0, 0)

    def activate(arm, request, timeout, guard):
        raise sf.InhibitError("cancelled during activation")

    monkeypatch.setattr(evo, "connect_leader", arms.__getitem__)
    monkeypatch.setattr(evo, "enter_output_standby", standby)
    monkeypatch.setattr(evo, "read_leader", lambda _: ZERO)
    monkeypatch.setattr(evo, "activate_leader_joint_control", activate)
    worker = evo.LeaderAlignment(lambda: None, lambda: measured, measured, limits)
    worker.run()
    assert "cancelled" in str(worker.error)
    assert not worker.approved.is_set()
    for arm in arms.values():
        arm.MasterSlaveConfig.assert_called_with(0xFA, 0, 0, 0)
        arm.MotionCtrl_2.assert_called_with(0, 1, 0, 0)
        arm.DisconnectPort.assert_called_once()
        arm.EnableArm.assert_not_called()
        arm.GripperCtrl.assert_not_called()


def test_drift_inhibits_confirmation(monkeypatch):
    from lerobot.robots.piper import evo_alignment as evo

    pose = dict.fromkeys(sf.SIDES, ZERO)
    worker = evo.LeaderAlignment(lambda: None, lambda: pose, pose, dict.fromkeys(sf.SIDES, BOUNDS))
    monkeypatch.setattr(evo, "read_leader", lambda port: (4001, *ZERO[1:]))
    with pytest.raises(RuntimeError, match="位置"):
        worker.verify_handover()
    with pytest.raises(RuntimeError, match="对齐"):
        worker.confirm()


@pytest.mark.parametrize("drift", [False, True])
def test_alignment_reuses_settled_pose_but_rechecks_after_confirmation(monkeypatch, drift):
    from lerobot.robots.piper import evo_alignment as evo

    clk = [100.0]
    monkeypatch.setattr(
        evo,
        "time",
        SimpleNamespace(
            monotonic=lambda: clk[0], time=lambda: clk[0], sleep=lambda s: clk.__setitem__(0, clk[0] + s)
        ),
    )
    pose = dict.fromkeys(sf.SIDES, ZERO)
    arms = {s + "leader": MagicMock() for s in sf.SIDES}
    worker = evo.LeaderAlignment(lambda: None, lambda: pose, pose, dict.fromkeys(sf.SIDES, BOUNDS))
    reads = []

    def read(port):
        reads.append(worker.stage)
        if drift and worker.stage == "handover":
            return (4001, *ZERO[1:])
        return ZERO

    def confirm(timeout):
        worker.confirm()
        return True

    monkeypatch.setattr(evo, "connect_leader", arms.__getitem__)
    monkeypatch.setattr(evo, "enter_output_standby", lambda arm, timeout, guard: guard())
    monkeypatch.setattr(evo, "activate_leader_joint_control", lambda arm, request, timeout, guard: request())
    monkeypatch.setattr(evo, "check_cached_follower_status", lambda arm: None)
    monkeypatch.setattr(evo, "read_leader", read)
    monkeypatch.setattr(worker.approved, "wait", confirm)
    worker.run()
    assert reads.count("aligning") == 4  # two fresh samples per leader
    assert reads.count("handover") == 2
    if drift:
        assert "位置已变化" in str(worker.error)
        assert worker.returned_at is None
    else:
        assert worker.error is None and worker.returned_at >= 103
    for arm in arms.values():
        arm.MasterSlaveConfig.assert_called_once_with(0xFA, 0, 0, 0)
        arm.DisconnectPort.assert_called_once()


@pytest.mark.parametrize("mode,code,age", [(1, 0x40, 0), (2, 0x40, 0), (1, 0, 0), (1, 0x41, 0), (1, 0x40, 1)])
def test_alignment_drive_health(monkeypatch, mode, code, age):
    from lerobot.robots.piper import evo_alignment as evo

    monkeypatch.setattr(evo, "time", SimpleNamespace(time=lambda: 10.0))
    arm = MagicMock()
    arm.GetArmStatus.return_value = SimpleNamespace(
        time_stamp=10.0, arm_status=SimpleNamespace(ctrl_mode=mode, mode_feed=1, err_code=0, arm_status=0)
    )
    motors = {f"motor_{j}": SimpleNamespace(foc_status_code=0x40) for j in range(1, 7)}
    motors["motor_6"].foc_status_code = code
    arm.GetArmLowSpdInfoMsgs.return_value = SimpleNamespace(time_stamp=10.0 - age, **motors)
    if (mode, code, age) == (1, 0x40, 0):
        evo.check_cached_follower_status(arm)
    else:
        with pytest.raises(RuntimeError):
            evo.check_cached_follower_status(arm)


def test_first_packet_in_batch_and_gap_guard():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    packets = [(0x155, (1.01, bytes(8))), (0x155, (1.02, struct.pack(">ii", 3500, 0)))]
    cmd = p.plan({}, ZERO, 1.03, packets)
    assert cmd[0][0] == 2250 and 0 not in p.unverified
    with pytest.raises(sf.InhibitError, match="discontinuity"):
        p.plan({}, ZERO, 2)


def test_gripper_fault():
    data = status(3)
    data[sf.POSE[-1]] = (3, bytes([0] * 6 + [2, 0]))
    with pytest.raises(sf.InhibitError, match="gripper fault"):
        sf.feedback("right", data, 3)


def test_gap_gripper_jump_waits_for_local_recovery():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    p.plan(frames(sf.TARGET, 1.01), ZERO, 1.01)
    for k in range(6):
        p.plan({}, ZERO, 1.11 + k / 10)
    assert p.plan(frames(sf.TARGET, 1.65, (*ZERO[:6], 35001)), ZERO, 1.65) is None
    assert p.unverified == {6}
    assert p.plan(frames(sf.TARGET, 1.68, (500, *ZERO[1:6], 35001)), ZERO, 1.68) == ((500, *ZERO[1:6]), None)
    assert p.plan({0x159: (1.69, struct.pack(">ii", 2000, 0))}, ZERO, 1.69) == (None, 2000)
    assert not p.unverified


def test_evo_role_handshake_and_enable(monkeypatch):
    from lerobot.robots.piper import evo_alignment as evo

    stamp = [100.0]

    class Bus:
        def __init__(self, ids):
            self.ids = list(ids)
            self.seq = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def settimeout(self, delay):
            pass

        def recv(self, n):
            stamp[0] += 0.004
            mid = self.ids[self.seq % len(self.ids)]
            self.seq += 1
            data = bytes(8)
            if len(self.ids) > 1:
                data = bytes([1, 0, 1, 0, 0, 0, 0, 0]) if mid == sf.STATUS else bytes([0] * 5 + [64, 0, 0])
            return struct.pack("=IB3x8s", mid, 8, data)

    arm = MagicMock()
    monkeypatch.setattr(evo, "time", SimpleNamespace(monotonic=lambda: stamp[0]))
    monkeypatch.setattr(evo, "_listen", lambda port, ids: Bus(ids))
    evo.enter_output_standby(arm, 3, lambda: None)
    assert stamp[0] >= 101.0
    arm.MasterSlaveConfig.assert_called_once_with(0xFC, 0, 0, 0)
    arm.EnableArm.assert_not_called()
    evo.activate_leader_joint_control(arm, lambda: None, 3, lambda: None)
    arm.EnableArm.assert_called_once_with(7)
    assert stamp[0] >= 101.4


def run_j5(plan, tick, leader, measured):
    now = 1 + (tick + 1) / 30
    actual = (*ZERO[:4], measured, 0, 0)
    data = {0x157: (now, struct.pack(">ii", leader, 0))}
    result = plan.plan(data, actual, now)
    if result is not None:
        assert abs(result[0][4] - measured) <= 5000
    return plan.pose[4]


@pytest.mark.parametrize("sign", [-1, 1])
def test_j5_temporarily_behind_reenters_ramp(sign):
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    # Old build failed at frame 4 (request 5.6 deg, issued 4.2, measured 0).
    for tick in range(5):
        sent = run_j5(p, tick, sign * tick * 1400, 0)
    assert sent == sign * 4200
    for tick in range(5, 16):
        before = sent
        sent = run_j5(p, tick, sign * 10000, before)
        assert abs(sent - before) <= 2500
    assert sent == sign * 10000


def test_j5_stall_still_stops():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    assert run_j5(p, 0, 0, 0) == 0
    with pytest.raises(sf.InhibitError, match="J5.*未有效跟进"):
        for k in range(1, 22):
            run_j5(p, k, 8000, 0)


def test_j5_planner_never_writes_outside_five_degrees():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    run_j5(p, 0, 0, 0)
    run_j5(p, 1, 4200, 0)
    with pytest.raises(sf.InhibitError, match="J5.*4.20.*-1.00.*5.20"):
        run_j5(p, 2, 5600, -1000)


def test_j5_high_rate_reversal_respects_feedback():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    import math

    sent = [0] * 5
    for tick in range(90):
        goal = round(16000 * math.sin(tick / 5))
        measured = sent[-4]
        sent.append(run_j5(p, tick, goal, measured))
        assert abs(sent[-1] - measured) <= 5000


def test_hold_message_reports_side_axis_and_units():
    hold = dict.fromkeys(sf.SIDES, ZERO)
    current = dict(hold, right=(*ZERO[:6], 5000))
    with pytest.raises(sf.InhibitError, match="右从臂 夹爪.*5.00 mm"):
        sf.Follow.check_hold(SimpleNamespace(actual=current, hold=hold))


@pytest.mark.parametrize("op", ["home_preset", "home_joint_zero"])
def test_station_home_moves_from_two_different_starts(op):
    from scripts.mem_collect import HOME_POSE, HOME_TARGETS

    destination = HOME_TARGETS[op]

    assert HOME_POSE == (4899, 21696, -32190, 9158, 37400, -11786, 69370)
    current = {"left": ZERO, "right": (6000, 25000, -40000, 4000, 39000, -8000, 69000)}
    ramp = sf.HomeReturn(current, destination, 0)
    for k in range(1, 440):
        now = k / 30
        goal = ramp.advance(now, current, now)
        if goal is None:
            break
        for side in sf.SIDES:
            for i, (old, new, target) in enumerate(zip(current[side], goal[side], destination, strict=True)):
                assert min(old, target) <= new <= max(old, target)
                assert abs(old - new) <= (335 if i == 6 else 501)
        current = goal
        if ramp.elapsed >= ramp.duration and ramp.goal_sent is None:
            ramp.goal_sent = now
    assert goal is None
    assert current == dict.fromkeys(sf.SIDES, destination)
    assert now > ramp.goal_sent + 0.2


@pytest.mark.parametrize("width", [77_280, 85_000])
def test_leader_gripper_feedback_overtravel_is_read_only(monkeypatch, width):
    from lerobot.robots.piper import evo_alignment as evo

    pose = (*ZERO[:6], width)
    home = dict.fromkeys(sf.SIDES, ZERO)
    worker = evo.LeaderAlignment(lambda: None, lambda: home, home, dict.fromkeys(sf.SIDES, BOUNDS))
    read = MagicMock(return_value=pose)
    monkeypatch.setattr(evo, "read_leader", read)
    for side in sf.SIDES:
        assert worker._read(side) == pose
    assert read.call_count == 2
    assert "夹爪" in sf.pose_limit_issue(pose, BOUNDS)
    assert evo.gripper_command(width, BOUNDS) == 70_000
    assert not evo.pose_matches({("left", 6): width / 1000}, {("left", 6): 69.370})


def test_leader_gripper_feedback_cap_preserves_other_profiles():
    issue = sf.pose_limit_issue((*ZERO[:6], 85_001), BOUNDS, leader=True)
    assert "85.001 mm" in issue and "85.000" in issue
    narrow = [*BOUNDS[:6], (0, 50_000)]
    assert sf.pose_limit_issue((*ZERO[:6], 56_000), narrow, leader=True)
    assert not sf.pose_limit_issue((*ZERO[:6], 73_000), BOUNDS)
    assert sf.pose_limit_issue((*ZERO[:6], 73_001), BOUNDS)


def test_gripper_overtravel_keeps_raw_input_but_checks_bounded_output():
    p = sf.AbsoluteTargets(BOUNDS)
    seed = (*ZERO[:6], 69370)
    p.start_following(seed, 1)
    assert p.plan(frames(sf.TARGET, 1.01, (*ZERO[:6], 75530)), seed, 1.02) == (None, 70000)
    assert p.raw[6] == 75530
    assert p.plan(frames(sf.TARGET, 1.03, (*ZERO[:6], 100000)), seed, 1.04) is None
    assert p.plan(frames(sf.TARGET, 1.05, (*ZERO[:6], 100001)), seed, 1.06) is None
    assert p.raw[6] == 100001 and p.unverified == {6}
    assert p.plan(frames(sf.TARGET, 1.07, (*ZERO[:6], 75530)), seed, 1.08) is None
    assert not p.unverified


@pytest.mark.parametrize("bad", [38001, 96000, -96000])
def test_bad_axis_cancels_ramp_without_replaying_old_target(bad):
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    p.plan(frames(sf.TARGET, 1.01), ZERO, 1.01)
    assert p.plan({0x155: (1.04, struct.pack(">ii", 8000, 0))}, ZERO, 1.04)[0][0] == 2250
    measured = (800, *ZERO[1:])
    result = p.plan({0x155: (1.07, struct.pack(">ii", bad, 500))}, measured, 1.07)
    assert result == ((800, 500, 0, 0, 0, 0), None)
    assert p.unverified == {0}
    assert p.plan({}, measured, 1.10) is None
    assert p.plan({0x155: (1.06, struct.pack(">ii", 800, 500))}, measured, 1.11) is None
    assert p.plan({0x155: (1.12, struct.pack(">ii", 4801, 500))}, measured, 1.12) is None
    assert p.unverified == {0}
    assert p.plan({0x155: (1.15, struct.pack(">ii", 1800, 500))}, measured, 1.15)[0][0] == 1800
    assert not p.unverified


def test_recovery_near_feedback_does_not_continue_old_ramp():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    run_j5(p, 0, 0, 0)
    assert run_j5(p, 1, 4200, 0) == 4200
    assert run_j5(p, 2, 100000, 0) == 4200
    # +4.2 to -0.9 spans 5.1 degrees. Hold at feedback until the old
    # in-flight reference expires, then follow the new target.
    assert run_j5(p, 3, -900, 0) == 0
    for tick in range(4, 8):
        sent = run_j5(p, tick, -900, 0)
    assert sent == -900


def test_bad_target_does_not_hide_tracking_fault():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    run_j5(p, 0, 0, 0)
    run_j5(p, 1, 4200, 0)
    assert run_j5(p, 2, 100000, 0) == 4200
    assert 4 in p.unverified
    with pytest.raises(sf.InhibitError, match="J5.*跟踪误差"):
        run_j5(p, 3, 100000, -1000)


def test_rejected_sample_does_not_mask_stalled_drive():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    run_j5(p, 0, 0, 0)
    run_j5(p, 1, 4200, 0)
    with pytest.raises(sf.InhibitError, match="J5.*未有效跟进"):
        for k in range(2, 22):
            run_j5(p, k, 100000, 0)


def test_bad_gripper_packet_does_not_stop_joint_or_reopen_gripper():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    p.plan(frames(sf.TARGET, 1.01), ZERO, 1.01)
    assert p.plan(frames(sf.TARGET, 1.04, (400, *ZERO[1:6], 35001)), ZERO, 1.04) == ((400, *ZERO[1:6]), None)
    assert p.unverified == {6}
    # No new gripper packet. The last value cannot become a command on its own.
    assert p.plan({}, ZERO, 1.08) is None
    view = SimpleNamespace(
        phase="active", plans=dict.fromkeys(sf.SIDES, p), actual=dict.fromkeys(sf.SIDES, ZERO)
    )
    assert sf.Follow.info(view)["blocked"] == [[6], [6]]


def test_handover_cannot_stack_two_position_tolerances():
    from lerobot.robots.piper import evo_alignment as evo

    goal = dict.fromkeys(sf.SIDES, ZERO)
    follower = dict.fromkeys(sf.SIDES, (3500, *ZERO[1:]))
    leader = dict.fromkeys(sf.SIDES, (7000, *ZERO[1:]))
    worker = evo.LeaderAlignment(lambda: None, lambda: follower, goal, dict.fromkeys(sf.SIDES, BOUNDS))
    with pytest.raises(RuntimeError, match="位置已变化"):
        worker.verify_handover(evo.pose_map(leader))


def test_heartbeat_retry_cannot_revive_expired_lease(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(sf, "time", SimpleNamespace(monotonic=lambda: now[0]))
    lease = sf.Lease()
    lease.claim(TOKEN)
    now[0] = 10.65
    assert lease.renew(TOKEN)
    now[0] = 11.36
    assert not lease.renew(TOKEN)
    with pytest.raises(sf.InhibitError, match="heartbeat"):
        lease.check(TOKEN)


def test_home_and_takeover_share_larger_tolerance_without_relaxing_sensor_stability():
    from lerobot.robots.piper import evo_alignment as evo

    edge = (4000, *ZERO[1:6], 4000)
    pose = dict.fromkeys(sf.SIDES, ZERO)
    actual = dict.fromkeys(sf.SIDES, edge)
    ramp = sf.HomeReturn(pose, ZERO, 0)
    ramp.goal_sent = 0
    assert ramp.advance(0.01, actual, 0.01) is not None
    assert ramp.advance(0.22, actual, 0.22) is None
    sf.Follow.check_hold(SimpleNamespace(actual=actual, hold=pose))
    worker = evo.LeaderAlignment(lambda: None, lambda: pose, pose, dict.fromkeys(sf.SIDES, BOUNDS))
    worker.verify_handover(evo.pose_map(actual))
    assert evo.HANDOVER_TIMEOUT_S == 120
    assert evo._RECOVERY_SPAN_RAW == 2000
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    assert p.plan(frames(sf.TARGET, 1.04, edge), ZERO, 1.04) == ((2500, *ZERO[1:6]), 4000)
    assert not p.unverified


@pytest.mark.parametrize("sign", [-1, 1])
def test_large_teaching_step_is_accepted_but_needs_fresh_input_for_long_ramp(sign):
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    run_j5(p, 0, 0, 0)
    goal = sign * 30_000
    assert run_j5(p, 1, goal, 0) == sign * 2500
    assert 4 not in p.unverified
    assert p.plan({}, tuple(p.pose), 1.09) is None
    for tick in range(2, 16):
        before = p.pose[4]
        assert abs(run_j5(p, tick, goal, before) - before) <= 2500
    assert p.pose[4] == goal
    assert run_j5(p, 16, -sign, goal) == goal
    assert 4 in p.unverified


@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("start,goal", [(0, 35000), (70000, 35000)])
def test_gripper_takes_large_steps_only_with_fresh_samples(gap, start, goal):
    p = sf.AbsoluteTargets(BOUNDS)
    actual = (*ZERO[:6], start)
    p.start_following(actual, 1)
    p.plan(frames(sf.TARGET, 1.01, actual), actual, 1.01)
    now = 1.01
    if gap:
        for _ in range(6):
            now += 0.1
            assert p.plan({}, actual, now) is None
    sign = 1 if goal > start else -1
    for offset in (12000, 24000, 35000):
        now += 0.04
        packet = {0x159: (now, struct.pack(">ii", goal, 0))}
        assert p.plan(packet, actual, now) == (None, start + sign * offset)
        assert p.plan(packet, actual, now + 0.01) is None
        actual = (*ZERO[:6], start + sign * offset)
    assert 6 not in p.unverified


def test_sparse_joint_restarts_at_the_hold_written_by_another_joint():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    p.plan(frames(sf.TARGET, 1.01), ZERO, 1.01)
    cmd = p.plan({0x155: (1.05, struct.pack(">ii", 30000, 0))}, ZERO, 1.05)
    assert cmd[0][0] == 2500
    cmd = p.plan({0x156: (1.09, struct.pack(">ii", 500, 0))}, ZERO, 1.09)
    assert cmd[0][0] == 0
    cmd = p.plan({0x155: (1.13, struct.pack(">ii", 30000, 0))}, ZERO, 1.13)
    assert cmd[0][0] == 2500


def test_gripper_cap_applies_once_per_cycle_and_restarts_at_feedback():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    p.plan(frames(sf.TARGET, 1.01), ZERO, 1.01)
    packets = [(0x159, (t, struct.pack(">ii", width, 0))) for t, width in [(1.02, 35000), (1.03, 70000)]]
    assert p.plan({}, ZERO, 1.04, packets) == (None, 12000)
    for tick in range(6):
        assert p.plan({}, ZERO, 1.14 + tick / 10) is None
    actual = (*ZERO[:6], 20000)
    assert p.plan({0x159: (1.67, struct.pack(">ii", 50000, 0))}, actual, 1.67) == (None, 32000)


def test_lag_grace_is_bounded_and_does_not_restart_when_side_changes():
    plans = {s: sf.AbsoluteTargets(BOUNDS) for s in sf.SIDES}
    for plan in plans.values():
        plan.start_following(ZERO, 1)
    sim = SimpleNamespace(plans=plans, actual=dict.fromkeys(sf.SIDES, ZERO), lag_since=None)
    sim.actual["left"] = (8000, *ZERO[1:])
    assert not sf.Follow.tracking_ready(sim, 1, 1)
    sim.actual["left"] = ZERO
    sim.actual["right"] = (5001, *ZERO[1:])
    assert not sf.Follow.tracking_ready(sim, 1.09, 1.09)
    with pytest.raises(sf.InhibitError, match="右从臂 J1.*跟踪误差"):
        sf.Follow.tracking_ready(sim, 1.11, 1.11)
    sim.lag_since = None
    sim.actual["right"] = (8001, *ZERO[1:])
    with pytest.raises(sf.InhibitError, match="右从臂 J1.*跟踪误差"):
        sf.Follow.tracking_ready(sim, 2, 2)


def test_slow_feedback_recovers_after_old_stall_timeout():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    run_j5(p, 0, 0, 0)
    for tick in range(1, 14):
        run_j5(p, tick, 8000, 0)
    for tick in range(14, 18):
        run_j5(p, tick, 8000, p.pose[4])
    assert p.pose[4] == 8000


def test_transition_requires_quiet_on_both_leaders():
    buses = {s: SimpleNamespace(frames={}) for s in sf.SIDES}
    buses["left"].frames[sf.STATUS] = (5.22, bytes(8))
    buses["right"].frames[sf.STATUS] = (5.49, bytes(8))
    assert not sf.leader_buses_quiet(buses, 5.68, 0.68)
    assert sf.leader_buses_quiet(buses, 5.81, 0.81)
    buses["right"].frames[sf.STATUS] = (7.99, bytes(8))
    assert not sf.leader_buses_quiet(buses, 8, 3)
    with pytest.raises(sf.InhibitError, match="右主臂"):
        sf.leader_buses_quiet(buses, 8, 5)


STOPPED_TEACH = bytes.fromhex("0200010201000000")


@pytest.fixture
def startup(tmp_path, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(sf, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0]))
    monkeypatch.setattr(sf, "LOCK", tmp_path / "test.lock")
    monkeypatch.setattr(sf, "verify_ports", lambda: None)
    monkeypatch.setattr(sf, "station_limits", lambda _: BOUNDS)
    monkeypatch.setattr(sf, "Monitor", lambda *args: MagicMock(frames={}, packets=None))
    restore = MagicMock()
    monkeypatch.setattr(sf, "restore_leader_input", restore)
    arms = {s: MagicMock() for s in sf.SIDES}
    for side, arm in arms.items():
        arm.piper.GetCanName.return_value = side + "follower"
        arm.piper.GetPiperFirmwareVersion.return_value = "S-V1.9-1"
    lease = sf.Lease()
    lease.claim(TOKEN)
    follow = sf.Follow(SimpleNamespace(arms=arms), lease, TOKEN, ZERO)

    def tick(teach=None, enabled=0, leader=False, change=None, pulse=True):
        clock[0] += 0.05
        now = clock[0]
        if pulse:
            assert lease.renew(TOKEN)
        for side in sf.SIDES:
            follow.outputs[side].frames = status(now, enabled, 1) if side == "left" else status(now)
        if teach is not None:
            follow.outputs["left"].frames[sf.STATUS] = (now, teach)
        if leader:
            follow.inputs["right"].frames.update(status(now))
        if change:
            change(follow, now)
        follow.step()

    try:
        yield follow, tick, restore
    finally:
        follow.close()


def assert_no_motion(follow):
    for arm in follow.arm.values():
        arm.JointCtrl.assert_not_called()
        arm.GripperCtrl.assert_not_called()
        arm.EnableArm.assert_not_called()


@pytest.mark.parametrize("enabled", [0, 64])
def test_home_recovers_both_roles_before_arming(startup, enabled):
    follow, tick, restore = startup
    left, right = follow.arm.values()
    for _ in range(12):
        tick(STOPPED_TEACH, enabled, leader=True)
    restore.assert_called_once_with("rightleader")
    left.MotionCtrl_2.assert_not_called()
    right.MotionCtrl_2.assert_not_called()
    assert_no_motion(follow)
    assert left.SearchPiperFirmwareVersion.call_count == bool(enabled)
    # The real switch produces a brief teaching burst, then the stationary arm goes quiet.
    tick(STOPPED_TEACH, enabled, change=lambda f, t: f.inputs["right"].frames.update(frames(sf.TARGET, t)))
    for _ in range(7):
        tick(STOPPED_TEACH, enabled)
    left.MotionCtrl_2.assert_called_once_with(1, 1, 20, 0)
    right.MotionCtrl_2.assert_not_called()
    assert follow.phase == "checking"
    assert_no_motion(follow)
    tick(enabled=enabled)
    assert follow.phase == "arming"
    right.MotionCtrl_2.assert_called_once_with(1, 1, 20, 0)
    left.MotionCtrl_2.assert_called_once_with(1, 1, 20, 0)
    restore.assert_called_once_with("rightleader")
    assert_no_motion(follow)
    with pytest.raises(sf.InhibitError, match="teaching"):
        tick(STOPPED_TEACH, enabled)


@pytest.mark.parametrize("missing", ["leader", "follower", "firmware"])
def test_role_timeout_never_blindly_retries_or_enables(startup, missing):
    follow, tick, restore = startup
    if missing == "firmware":
        follow.arm["left"].GetPiperFirmwareVersion.return_value = -0x4AF
    with pytest.raises(sf.InhibitError, match="角色恢复超时"):
        for i in range(105):
            tick(STOPPED_TEACH, 64, leader=missing == "leader" and i < 12)
    assert restore.call_count == (missing == "leader")
    assert follow.arm["left"].MotionCtrl_2.call_count == (missing == "follower")
    assert_no_motion(follow)


@pytest.mark.parametrize("reason", ["busy", "motion", "fault", "drive", "old", "other", "pulse", "leader"])
def test_recovery_does_not_take_over_uncertain_arms(startup, reason):
    follow, tick, restore = startup
    if reason == "old":
        follow.arm["left"].GetPiperFirmwareVersion.return_value = "S-V1.8-8"

    def disturb(f, now):
        data = f.outputs["left"].frames
        if reason == "busy":
            data[sf.STATUS] = (now, bytes.fromhex("0200010101000000"))
        if reason == "fault":
            data[sf.STATUS] = (now, bytes.fromhex("0205010201000001"))
        if reason == "drive":
            data[sf.DRIVES[1]] = (now, bytes(8))
        if reason == "motion":
            data[sf.POSE[0]] = (now, struct.pack(">ii", 900, 0))
        if reason == "other":
            f.outputs["right"].frames.update(frames(sf.TARGET, now))
        if reason == "leader":
            f.inputs["right"].frames.update(status(now, 64, 1))

    with pytest.raises(sf.InhibitError):
        for i in range(15):
            tick(STOPPED_TEACH, 64, leader=True, change=disturb if i >= 6 else None, pulse=reason != "pulse")
    restore.assert_not_called()
    for arm in follow.arm.values():
        arm.MotionCtrl_2.assert_not_called()
    assert_no_motion(follow)


def test_stopped_teach_is_not_normal_feedback():
    data = status(10, 64)
    data[sf.STATUS] = (10, STOPPED_TEACH)
    with pytest.raises(sf.InhibitError, match="teaching"):
        sf.feedback("leftfollower", data, 10)


def test_leader_config_matches_zero_offset_sdk_frame(monkeypatch):
    sock = MagicMock()
    monkeypatch.setattr(sf, "socket", SimpleNamespace(AF_CAN=1, SOCK_RAW=2, CAN_RAW=3, socket=sock))
    can = sock.return_value.__enter__.return_value
    can.send.return_value = 16
    sf.restore_leader_input("rightleader")
    can.bind.assert_called_once_with(("rightleader",))
    can.send.assert_called_once_with(struct.pack("=IB3x8s", 0x470, 8, bytes.fromhex("fa00000000000000")))


@pytest.mark.parametrize("j5", [-75000, -74961, 74406, 74961, 75000, 75001, -75001])
def test_j5_teaching_range_is_distinct_from_output(j5):
    limits = list(BOUNDS)
    limits[4] = (-69901, 69901)
    pose = (*ZERO[:4], j5, 0, 0)
    assert bool(sf.pose_limit_issue(pose, limits, leader=True)) == (abs(j5) > 75000)
    assert "J5" in sf.pose_limit_issue(pose, limits)
    plan = sf.AbsoluteTargets(limits)
    seed = (*ZERO[:4], 69000 if j5 > 0 else -69000, 0, 0)
    plan.start_following(seed, 0.0)
    assert plan._accept(4, j5, 0.01, seed[4]) == (abs(j5) <= 75000)
    assert plan.raw[4] == j5
    if plan.targets[4] is not None:
        assert abs(plan.targets[4]) == 69901


def test_teacher_switch_requires_new_drives_and_pose(startup):
    follow, tick, _ = startup
    for _ in range(12):
        tick(STOPPED_TEACH)
    left = follow.arm["left"]
    left.MotionCtrl_2.assert_called_once()
    stamp = follow.outputs["left"].frames[sf.DRIVES[0]]
    tick(change=lambda f, t: f.outputs["left"].frames.update({sf.DRIVES[0]: stamp}))
    assert follow.phase == "checking"
    assert "leftfollower" in follow.info()["recovery"]
    assert_no_motion(follow)
    tick()
    assert follow.phase == "arming"
    with pytest.raises(sf.InhibitError, match="mode changed"):
        tick(bytes(8))
    left.MotionCtrl_2.assert_called_once()


@pytest.mark.parametrize("sign", [-1, 1])
def test_leader_j5_overhang_only_moves_inward(monkeypatch, sign):
    from lerobot.robots.piper import evo_alignment as evo

    goal = dict.fromkeys(sf.SIDES, ZERO)
    limits = list(BOUNDS)
    limits[4] = (-69901, 69901)
    worker = evo.LeaderAlignment(lambda: None, lambda: goal, goal, dict.fromkeys(sf.SIDES, limits))
    worker.arms = {s: MagicMock() for s in sf.SIDES}
    monkeypatch.setattr(evo, "read_leader", lambda port: (*ZERO[:4], sign * 74961, 0, 0))
    monkeypatch.setattr(evo, "activate_leader_joint_control", lambda arm, request, timeout, guard: request())
    monkeypatch.setattr(evo, "check_cached_follower_status", lambda arm: None)
    start = worker.activate_alignment()
    for arm in worker.arms.values():
        arm.JointCtrl.assert_called_once_with(*ZERO[:4], sign * 74961, 0)
    worker.send_feedback({**start, ("right", 4): sign * 73.0})
    with pytest.raises(RuntimeError, match="J5"):
        worker.send_feedback(start)
    for arm in worker.arms.values():
        assert arm.JointCtrl.call_count == 2
    worker.send_feedback(evo.pose_map(goal))
    with pytest.raises(RuntimeError, match="J5"):
        worker.send_feedback(start)


def test_recheck_can_recover_after_five_outliers(monkeypatch):
    from lerobot.robots.piper import evo_alignment as evo

    clock = [0.0]
    monkeypatch.setattr(
        evo,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda dt: clock.__setitem__(0, clock[0] + dt)),
    )
    goal = dict.fromkeys(sf.SIDES, ZERO)
    worker = evo.LeaderAlignment(lambda: None, lambda: goal, goal, dict.fromkeys(sf.SIDES, BOUNDS))
    outlier = (*ZERO[:4], 75001, 0, 0)
    samples = iter([outlier] * 7 + [ZERO] * 3)
    monkeypatch.setattr(evo, "read_leader", lambda _: next(samples))
    assert worker._read("left") == ZERO
    monkeypatch.setattr(evo, "read_leader", lambda _: outlier)
    with pytest.raises(RuntimeError, match="复核未通过"):
        worker._read("right")
