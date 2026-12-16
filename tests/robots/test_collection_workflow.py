"""Offline workflow checks. No SDK, camera or CAN hardware should be opened."""

import struct
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lerobot.robots.piper import collection_checks as checks, software_follow as sf
from scripts import mem_collect as mc

BASE = "http://127.0.0.1:8765"
LIMITS = [(-90000, 90000)] * 6 + [(0, 70000)]
STOPPED = bytes.fromhex("0200010201000000")


def frames(now, status=bytes(8), drive=0):
    data = {mid: (now, bytes(8)) for mid in sf.POSE}
    data[sf.STATUS] = (now, status)
    for mid in sf.DRIVES:
        data[mid] = (now, bytes([0] * 5 + [drive, 0, 0]))
    return data


def test_passive_role_diagnosis():
    leader = "rightleader"
    follower = "leftfollower"
    assert checks.arm_status(leader, {}, 10, LIMITS)[0] == "wait"
    assert checks.arm_status(leader, frames(10), 10, LIMITS)[0] == "wait"
    assert checks.arm_status(follower, frames(10, STOPPED, 64), 10, LIMITS)[0] == "wait"
    assert checks.arm_status(follower, frames(10), 10, LIMITS)[0] == "ok"
    good = {mid: (10, bytes(8)) for mid in sf.TARGET}
    assert checks.arm_status(leader, good, 10, LIMITS)[0] == "ok"
    assert checks.arm_status(leader, good, 11, LIMITS)[0] == "wait"
    with pytest.raises(ValueError, match="运动目标"):
        checks.arm_status(follower, {**frames(10), **good}, 10, LIMITS)
    with pytest.raises(ValueError, match="示教"):
        checks.arm_status(follower, frames(10, bytes.fromhex("0200010101000000")), 10, LIMITS)
    with pytest.raises(sf.InhibitError, match="stale"):
        checks.arm_status(follower, frames(9), 10, LIMITS)
    with pytest.raises(ValueError, match="未待机"):
        checks.arm_status(leader, frames(10, drive=64), 10, LIMITS)
    bad = frames(10)
    bad[sf.POSE[0]] = (10, struct.pack(">ii", 120000, 0))
    with pytest.raises(ValueError, match="J1"):
        checks.arm_status(follower, bad, 10, LIMITS)


@pytest.mark.parametrize("fault", ["", "lock", "disk", "adapter", "camera", "limits"])
def test_self_check_uses_only_listeners(tmp_path, monkeypatch, fault):
    readers = {}

    def monitor(port, ids):
        readers[port] = MagicMock(frames={} if port.endswith("leader") else frames(10))
        return readers[port]

    def adapter(port):
        if fault == "adapter" and port == "leftleader":
            raise OSError("mismatch")
        return sf.SERIALS[port]

    def check_lock():
        if fault == "lock":
            raise ValueError("occupied")

    monkeypatch.setattr(checks, "adapter", adapter)
    monkeypatch.setattr(checks, "check_lock", check_lock)
    monkeypatch.setattr(
        checks,
        "time",
        SimpleNamespace(
            monotonic=lambda: 10, time=lambda: 10, perf_counter=lambda: 10, strftime=lambda _: "12:00:00"
        ),
    )
    monkeypatch.setattr(
        checks,
        "os",
        SimpleNamespace(
            access=lambda *args: True,
            W_OK=2,
            X_OK=1,
            statvfs=lambda _: SimpleNamespace(f_flag=0),
            ST_RDONLY=1,
        ),
    )
    monkeypatch.setattr(
        checks, "shutil", SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=4 * 1024**3))
    )
    monkeypatch.setattr(sf, "Monitor", monitor)
    monkeypatch.setattr(sf, "station_limits", lambda side: LIMITS)
    cam = SimpleNamespace(
        is_connected=True, serial_number=mc.SERIAL, latest_timestamp=9 if fault == "camera" else 9.96
    )
    robot = SimpleNamespace(cameras={"primary": cam})
    home = (999999, *mc.HOME_POSE[1:]) if fault == "limits" else mc.HOME_POSE
    probe = checks.StationCheck(tmp_path, tmp_path if fault == "disk" else None, home, mc.SERIAL)
    assert probe.result()["level"] == "pending"
    assert probe.sample(robot) is None
    probe.started -= 1
    cam.latest_timestamp += 0.03
    result = probe.sample(robot)
    assert len(result["items"]) == 8
    assert result["level"] == ("error" if fault else "wait")
    for reader in readers.values():
        assert [c[0] for c in reader.method_calls] == ["read", "read", "close"]


def test_recheck_does_not_start_motion_or_disturb_preview(tmp_path, monkeypatch):
    probe = MagicMock()
    probe.result.return_value = {"level": "pending"}
    probe.sample.return_value = {"level": "wait"}
    monkeypatch.setattr(mc, "StationCheck", lambda *args: probe)
    bot = MagicMock()
    bot.action_features = range(14)
    bot.get_observation.return_value = {
        **dict.fromkeys(range(14), 0),
        "primary": np.zeros((480, 640, 3), np.uint8),
    }
    monkeypatch.setattr(mc, "make_robot", lambda: bot)
    monkeypatch.setattr(mc, "Monitor", lambda *args: MagicMock(frames={}))
    rec = mc.Recorder(tmp_path, mc.make_robot)
    rec.handle(mc.Command(op="connect", version=0))
    assert rec.view["diagnostics"]["level"] == "pending"
    rec.tick(1, False)
    assert rec.diagnostics == {"level": "wait"}
    rec.handle(mc.Command(op="recheck", version=1))
    assert rec.check is probe and not rec.follow
    bot.connect.assert_called_once_with(calibrate=False)
    bot.send_action.assert_not_called()
    rec.handle(mc.Command(op="disconnect", version=2))
    probe.close.assert_called_once()
    assert not rec.view["diagnostics"] and not rec.robot


def test_restore_only_never_arms_or_moves(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(sf, "LOCK", tmp_path / "mock.lock")
    monkeypatch.setattr(sf, "verify_ports", lambda: None)
    monkeypatch.setattr(sf, "station_limits", lambda side: LIMITS)
    monkeypatch.setattr(sf, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0]))
    monkeypatch.setattr(sf, "Monitor", lambda *args: MagicMock(frames={}))
    bot = SimpleNamespace(
        arms={side: MagicMock() for side in sf.SIDES},
        action_features=range(14),
        get_observation=lambda: {**dict.fromkeys(range(14), 0), "primary": np.zeros((480, 640, 3), np.uint8)},
    )
    for side, arm in bot.arms.items():
        arm.piper.GetCanName.return_value = side + "follower"
    rec = mc.Recorder(tmp_path, lambda: bot)
    rec.mode, rec.robot, rec.jpg = "ready", bot, "photo"
    rec.publish()
    client = TestClient(mc.create_app(rec), base_url=BASE)
    body = {"op": "restore_roles", "version": 0, "home_pose": mc.HOME_POSE, "token": "x" * 32}

    def post():
        return client.post("/control", json=body, headers={"origin": BASE}).status_code

    try:
        assert post() == 409
        body["confirmed"] = True
        assert post() == 202
        rec.handle(rec.commands.get_nowait())
        role = rec.follow
        assert isinstance(role, mc.RestoreOnly)
        for _ in range(14):
            clock[0] += 0.05
            assert rec.lease.renew(body["token"])
            role.outputs["right"].frames = frames(clock[0])
            status = bytes.fromhex("0100010000000000") if role.recovery.requested else STOPPED
            role.outputs["left"].frames = frames(clock[0], status)
            rec.tick(clock[0], False)
            if role.complete:
                break
        assert role.complete
        assert rec.follow is None
        assert not rec.lease.renew(body["token"])
        assert "角色恢复完成" in rec.message
        assert role.phase == "checking"
        role.arm["left"].MotionCtrl_2.assert_called_once_with(1, 1, sf.SPEED_RATIO, 0)
        role.arm["right"].MotionCtrl_2.assert_not_called()
        for arm in role.arm.values():
            arm.EnableArm.assert_not_called()
            arm.JointCtrl.assert_not_called()
            arm.GripperCtrl.assert_not_called()
    finally:
        rec.stop_follow()
        client.close()


@pytest.mark.parametrize("failure", [False, True])
def test_save_stops_before_finalizing_and_never_retries(tmp_path, monkeypatch, failure):
    rec = mc.Recorder(tmp_path)
    rec.robot = MagicMock()
    monkeypatch.setattr(mc, "Monitor", lambda *args: MagicMock(frames={}))
    rec.mode = "recording"
    rec.follow = MagicMock()
    rec.session.ds = MagicMock()
    rec.session.frames = 10
    calls = []
    rec.follow.close.side_effect = lambda: calls.append("stop")
    rec.session.ds.save_episode.side_effect = lambda: calls.append("save")
    rec.session.ds.finalize.side_effect = lambda: calls.append("finalize")

    def verify(session):
        calls.append("verify")
        assert rec.follow is None and session.ds is None and session.count == 1
        if failure:
            raise ValueError("video")

    monkeypatch.setattr(mc, "verify_latest", verify)
    rec.handle(mc.Command(op="save", version=0, verify=True))
    assert calls == ["stop", "save", "finalize", "verify"]
    assert rec.mode == "ready" and rec.session.count == 1
    assert ("验收失败" in rec.message) == failure


def test_post_processing_is_scoped_to_current_batch(tmp_path, monkeypatch):
    rec = mc.Recorder(tmp_path)
    rec.session.path = tmp_path / "raw" / "piper_test"
    rec.session.count = 1
    rec.session.task = "task"
    export = SimpleNamespace(
        convert=MagicMock(return_value={"episodes": 1, "instruction": "task"}), package=MagicMock()
    )
    monkeypatch.setitem(sys.modules, "lerobot.datasets.piper_rmbench.export", export)
    preview = SimpleNamespace(render=lambda root, episode, path: path.write_text("replay"))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.piper_rmbench.preview", preview)
    rec.session.root = tmp_path / "raw"
    (tmp_path / "exports").mkdir()

    def send(op, **kwargs):
        rec.handle(mc.Command(op=op, version=rec.version, **kwargs))

    send("preview", task_name="../invalid")
    send("preview", task_name="demo", episode=1)
    rec.robot = MagicMock()
    send("preview", task_name="demo")
    export.convert.assert_not_called()
    rec.robot = None
    send("preview", task_name="demo")
    export.convert.assert_called_once()
    assert rec.export_dir.parent == tmp_path / "exports"
    web = TestClient(mc.create_app(rec), base_url=BASE)
    try:
        assert web.get("/replay/other.html").status_code == 404
        assert web.get("/replay/" + rec.replay.name).text == "replay"
    finally:
        web.close()
    send("package")
    export.package.assert_not_called()
    send("package", confirmed=True)
    send("package", confirmed=True)
    export.package.assert_called_once_with(rec.export_dir, rec.archive)
    send("new")
    assert not any((rec.archive, rec.export_dir, rec.replay))


def test_preview_saved_episode_while_connected(tmp_path, monkeypatch):
    rec = mc.Recorder(tmp_path / "raw")
    s = rec.session
    s.path, s.count, s.task = s.root / "piper_test", 5, "demo"
    s.path.mkdir(parents=True)
    monkeypatch.setattr(mc.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * 1024**3))
    s.ds = MagicMock()  # Empty appender after discarding a take. It must not be finalized.
    rec.robot = robot = MagicMock()
    rec.mode, rec.jpg = "ready", "live"
    rec.publish()
    gate = threading.Event()

    def render(root, episode, path, *, expected_count):
        assert (root, episode, expected_count) == (s.path, 3, 5)
        assert not path.is_relative_to(s.root)
        assert gate.wait(5)
        path.parent.mkdir(parents=True)
        path.write_text("episode four")

    renderer = MagicMock(side_effect=render)
    monkeypatch.setitem(
        sys.modules, "lerobot.datasets.piper_rmbench.preview", SimpleNamespace(render_recording=renderer)
    )
    web = TestClient(mc.create_app(rec), base_url=BASE)

    def post(op, **extra):
        return web.post(
            "/control", headers={"origin": BASE}, json={"op": op, "version": rec.version, **extra}
        ).status_code

    try:
        for mode in ("recording", "review", "saving", "verifying"):
            rec.mode = mode
            rec.publish()
            assert post("preview") == 409
        rec.mode = "ready"
        rec.follow = SimpleNamespace(info=lambda: {"phase": "active"})
        rec.publish()
        assert post("preview") == 409
        rec.follow = None
        rec.publish()
        assert post("preview", episode=5) == 409
        assert post("preview", episode=3) == 202
        rec.handle(rec.commands.get_nowait())
        assert rec.view["previewing"] == 4 and rec.view["jpg"] == "live"
        for op in ("start", "new", "preview", "package", "disconnect", "home_preset"):
            assert post(op) == 409
        assert post("halt") == 202
        gate.set()
        rec.replay_job[2].result(timeout=5)
        rec.finish_replay()
        link = "/replay/" + rec.view["saved_replays"]["4"]
        assert web.get(link).text == "episode four"
        assert web.get("/replay/unknown.html").status_code == 404
        assert not rec.view["previewing"] and rec.mode == "ready" and rec.robot is robot
        assert rec.replay is rec.export_dir is rec.archive is None
        assert (s.path, s.count, s.task) == (s.root / "piper_test", 5, "demo")
        assert not s.ds.mock_calls and not robot.mock_calls
        rec.handle(mc.Command(op="preview", version=rec.version, episode=3))
        renderer.assert_called_once()
        assert post("package") == 409
        assert post("start", task=s.task) == 202
        rec.handle(rec.commands.get_nowait())
        assert rec.mode == "recording" and rec.session is s and s.count == 5
        rec.handle(mc.Command(op="discard", version=rec.version))
        assert rec.mode == "ready" and web.get(link).status_code == 200
        rec.handle(mc.Command(op="new", version=rec.version))
        assert not rec.view["saved_replays"] and web.get(link).status_code == 404
    finally:
        gate.set()
        rec.replay_pool.shutdown()
        web.close()


def test_replay_failure_keeps_live_session(tmp_path, monkeypatch):
    rec = mc.Recorder(tmp_path / "raw")
    rec.session.path, rec.session.count = rec.session.root / "batch", 1
    rec.robot, rec.mode = MagicMock(), "ready"
    renderer = MagicMock(side_effect=ValueError("bad video"))
    monkeypatch.setitem(
        sys.modules, "lerobot.datasets.piper_rmbench.preview", SimpleNamespace(render_recording=renderer)
    )
    rec.handle(mc.Command(op="preview", version=0))
    rec.replay_pool.shutdown()
    rec.finish_replay()
    assert rec.mode == "ready" and rec.session.count == 1
    assert "bad video" in rec.message and not rec.view["previewing"] and not rec.saved_replays


@pytest.mark.parametrize("finish", ["save", "discard", "halt", "verify", "lost", "check"])
def test_foreground_session_cycles_only_after_deliberate_take(tmp_path, monkeypatch, finish):
    token = "cycle-session-123456789012345"
    rec = mc.Recorder(tmp_path, factory=MagicMock())
    rec.robot = MagicMock()
    rec.mode, rec.jpg = "ready", "frame"
    rec.publish()
    sess = rec.session
    controllers = []

    def prepare(robot, task):
        sess.task = task
        sess.frames = 0
        sess.ds = MagicMock()

    monkeypatch.setattr(sess, "start", prepare)

    def checks():
        rec.diagnostics = {"level": "error" if finish == "check" and controllers else "ok"}

    monkeypatch.setattr(rec, "begin_check", checks)

    def make_follow(robot, lease, key, home):
        assert key == token and home == mc.HOME_POSE
        lease.check(key, require_pulse=True)
        ctrl = MagicMock(phase="sync")
        ctrl.info.side_effect = lambda: {"phase": ctrl.phase}
        ctrl.alignment.stage = "aligned"
        ctrl.alignment.approved.is_set.return_value = False
        ctrl.confirm.side_effect = lambda _: setattr(ctrl, "phase", "active")
        ctrl.step.side_effect = lambda: lease.check(key)
        controllers.append(ctrl)
        return ctrl

    monkeypatch.setattr(mc, "Follow", make_follow)

    def verify(s):
        assert s.count == 1 and rec.follow is None
        if finish == "halt":
            rec.lease.revoke()
        if finish == "verify":
            raise ValueError("bad video")

    monkeypatch.setattr(mc, "verify_latest", verify)
    rec.robot.action_features = list(range(14))
    rec.robot.get_observation.return_value = {
        **dict.fromkeys(range(14), 0.0),
        "primary": np.zeros((480, 640, 3), dtype=np.uint8),
    }
    web = TestClient(mc.create_app(rec), base_url=BASE)

    def post(op, key=token, expected=202, **kw):
        data = dict(
            op=op,
            version=rec.version,
            task="cake",
            token=key,
            continuous=op in ("start", "save", "discard"),
            **kw,
        )
        assert web.post("/control", headers={"origin": BASE}, json=data).status_code == expected
        if expected == 202 and op not in ("pulse", "halt"):
            rec.handle(rec.commands.get_nowait())

    try:
        post("continuous", confirmed=True, home_pose=mc.HOME_POSE)
        assert rec.mode == "preparing" and rec.view["continuous"]
        post("pulse")
        rec.tick(0, False)
        rec.publish()
        controllers[0].confirm.assert_called_once_with(token)
        post("start", key="x" * 30, expected=409)
        post("start")
        assert rec.mode == "recording"
        sess.frames = 30
        writer = sess.ds
        post("discard" if finish == "discard" else "save")
        controllers[0].close.assert_called_once_with(keep_lease=True)
        assert rec.session.count == int(finish != "discard")
        if finish == "discard":
            writer.clear_episode_buffer.assert_called_once()
            writer.save_episode.assert_not_called()
        else:
            writer.save_episode.assert_called_once()
        if finish == "lost":
            post("halt")
        rec.tick(0, False)
        rec.publish()
        if finish in ("save", "discard"):
            assert rec.mode == "ready" and len(controllers) == 2
            post("start")
            assert rec.mode == "recording" and rec.session.task == "cake"
            post("halt")
            rec.tick(0, False)
        else:
            assert len(controllers) == 1
        assert not rec.view["continuous"] and rec.follow is None
        post("start", expected=409)
    finally:
        web.close()


def test_reject_appending_mm_to_binary_before_writer(tmp_path, monkeypatch):
    s = mc.Session(tmp_path)
    s.path = tmp_path / "binary"
    (s.path / "meta").mkdir(parents=True)
    (s.path / "meta/info.json").write_text("{}")
    monkeypatch.setattr(mc.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * 1024**3))
    with pytest.raises(ValueError, match="旧批次"):
        s.start(MagicMock(), "cake")
    assert s.ds is None


def test_continuous_real_writer_roundtrip(tmp_path):
    """Use the same LeRobot writer with synthetic feedback, including an abandoned middle take."""
    if not hasattr(mc.LeRobotDataset, "create"):
        pytest.skip("Run on a station with LeRobot installed")
    from lerobot.datasets.piper_rmbench.portable.piper_contract import DUAL_MOTOR_NAMES
    from lerobot.datasets.piper_rmbench.reader import PiperReader

    actions = dict.fromkeys(DUAL_MOTOR_NAMES, float)
    robot = SimpleNamespace(
        action_features=actions, observation_features={**actions, "primary": (480, 640, 3)}
    )
    session = mc.Session(tmp_path)
    try:
        for k in range(3):
            session.start(robot, "cake")
            for i in range(13):
                values = np.zeros(14, dtype=np.float32)
                values[[0, 7]] = i / 100
                values[[6, 13]] = 69.37 - i - k, 45.125 + i / 2
                session.sample(values, np.full((480, 640, 3), 25 * (1 + k) + i, np.uint8))
            if k == 1:
                session.discard()
                continue
            session.save()
            assert "mm" in mc.verify_latest(session)
        reader = PiperReader(session.path, "primary")
        assert reader.gripper_unit == "mm" and len(reader.episodes) == session.count == 2
        for e, k in zip(reader.episodes, (0, 2), strict=True):
            x, y, t, task = reader.read(e)
            assert x.shape == y.shape == (12, 14) and task == "cake"
            np.testing.assert_allclose(x[0, [6, 13]], [69.37 - k, 45.125])
            np.testing.assert_allclose(y[-1, [6, 13]], [57.37 - k, 51.125])
            assert abs(float(next(reader.images(e, t)).mean()) - 25 * (1 + k)) < 5
    finally:
        session.close()
