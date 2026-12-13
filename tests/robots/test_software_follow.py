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
            assert 0 < ret[0][0] - pos[0] <= 1700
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
    # Only 10 ms elapsed since the last input cycle, so catch-up is 0.5 degree.
    assert cmd == ((0, 500, 0, 0, 0, 0), None)
    cmd = p.plan(frames(sf.TARGET, 1.06, (1000, 1000, 0, 0, 0, 0, 1000)), ZERO, 1.06)
    assert cmd == ((1000, 1000, 0, 0, 0, 0), 1000)
    assert not p.unverified
    with pytest.raises(sf.InhibitError, match="sudden"):
        p.plan(frames(sf.TARGET, 1.09, (20000, *ZERO[1:])), ZERO, 1.09)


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
        with pytest.raises(sf.InhibitError, match="lost CAN"):
            tick(1, 0, 600)
        left.JointCtrl.assert_called_once()
        clock[0] += 1
        assert not lease.renew(TOKEN)
        with pytest.raises(sf.InhibitError, match="heartbeat"):
            follow.step()
    finally:
        follow.close()
    assert not lease.renew(TOKEN)


def test_control_api(tmp_path, monkeypatch):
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
        assert post("home_preset", True, home=ZERO) == 409
        assert post("home_preset", False) == 409
        assert post("home_preset", True, "") == 409
        assert post("home_preset", True) == 202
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
    monkeypatch.setattr(evo, "read_leader", lambda port: (2001, *ZERO[1:]))
    with pytest.raises(RuntimeError, match="位置"):
        worker.verify_handover()
    with pytest.raises(RuntimeError, match="对齐"):
        worker.confirm()


def test_first_packet_in_batch_and_gap_guard():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    packets = [(0x155, (1.01, bytes(8))), (0x155, (1.02, struct.pack(">ii", 3500, 0)))]
    cmd = p.plan({}, ZERO, 1.03, packets)
    assert cmd[0][0] == 1500 and 0 not in p.unverified
    with pytest.raises(sf.InhibitError, match="discontinuity"):
        p.plan({}, ZERO, 2)


def test_gripper_fault():
    data = status(3)
    data[sf.POSE[-1]] = (3, bytes([0] * 6 + [2, 0]))
    with pytest.raises(sf.InhibitError, match="gripper fault"):
        sf.feedback("right", data, 3)


def test_gap_gripper_jump_stops():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    p.plan(frames(sf.TARGET, 1.01), ZERO, 1.01)
    for k in range(6):
        p.plan({}, ZERO, 1.11 + k / 10)
    with pytest.raises(sf.InhibitError, match="夹爪恢复"):
        p.plan(frames(sf.TARGET, 1.65, (*ZERO[:6], 14000)), ZERO, 1.65)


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
        assert abs(sent - before) <= 1667
    assert sent == sign * 10000


def test_j5_stall_still_stops():
    p = sf.AbsoluteTargets(BOUNDS)
    p.start_following(ZERO, 1)
    assert run_j5(p, 0, 0, 0) == 0
    with pytest.raises(sf.InhibitError, match="J5.*未有效跟进"):
        for k in range(1, 16):
            run_j5(p, k, 8000, 0)


def test_j5_previous_command_error_stops_immediately():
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
    current = dict(hold, right=(*ZERO[:6], 3000))
    with pytest.raises(sf.InhibitError, match="右从臂 夹爪.*3.00 mm"):
        sf.Follow.check_hold(SimpleNamespace(actual=current, hold=hold))


def test_station_home_moves_from_two_different_starts():
    from scripts.mem_collect import HOME_POSE

    assert HOME_POSE == (4899, 21696, -32190, 9158, 37400, -11786, 69370)
    current = {"left": ZERO, "right": (6000, 25000, -40000, 4000, 39000, -8000, 69000)}
    ramp = sf.HomeReturn(current, HOME_POSE, 0)
    for k in range(1, 440):
        now = k / 30
        goal = ramp.advance(now, current, now)
        if goal is None:
            break
        for side in sf.SIDES:
            for i, (old, new, target) in enumerate(zip(current[side], goal[side], HOME_POSE, strict=True)):
                assert min(old, target) <= new <= max(old, target)
                assert abs(old - new) <= (335 if i == 6 else 501)
        current = goal
        if ramp.elapsed >= ramp.duration and ramp.goal_sent is None:
            ramp.goal_sent = now
    assert goal is None
    assert current == dict.fromkeys(sf.SIDES, HOME_POSE)
    assert now > ramp.goal_sent + 0.2


def test_gripper_overtravel_keeps_raw_input_but_checks_bounded_output():
    p = sf.AbsoluteTargets(BOUNDS)
    seed = (*ZERO[:6], 69370)
    p.start_following(seed, 1)
    assert p.plan(frames(sf.TARGET, 1.01, (*ZERO[:6], 75530)), seed, 1.02) == (None, 70000)
    assert p.raw[6] == 75530
    assert p.plan(frames(sf.TARGET, 1.03, (*ZERO[:6], 100000)), seed, 1.04) is None
    with pytest.raises(sf.InhibitError, match="夹爪目标异常"):
        p.plan(frames(sf.TARGET, 1.05, (*ZERO[:6], 100001)), seed, 1.06)


def test_transition_requires_quiet_on_both_leaders():
    buses = {s: SimpleNamespace(frames={}) for s in sf.SIDES}
    buses["left"].frames[sf.STATUS] = (5.22, bytes(8))
    buses["right"].frames[sf.STATUS] = (5.49, bytes(8))
    assert not sf.leader_buses_quiet(buses, 5.68, 0.68)
    assert sf.leader_buses_quiet(buses, 5.81, 0.81)
    buses["right"].frames[sf.STATUS] = (7.99, bytes(8))
    with pytest.raises(sf.InhibitError, match="右主臂"):
        sf.leader_buses_quiet(buses, 8, 3)
