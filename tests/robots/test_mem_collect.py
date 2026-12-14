import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from scripts.mem_collect import HOME_POSE, LeRobotDataset, Recorder, create_app, make_robot


class FakeRobot:
    def __init__(self):
        template = make_robot()
        self.action_features = template.action_features
        self.observation_features = template.observation_features
        self.frame = 0

    def connect(self, calibrate):
        assert not calibrate

    def get_observation(self):
        self.frame += 1
        result = {
            k: float(self.frame % 2 if "gripper" in k else self.frame / 100) for k in self.action_features
        }
        result["primary"] = np.full((480, 640, 3), self.frame % 255, np.uint8)
        return result

    def disconnect(self):
        pass


def test_collect(tmp_path):
    rec = Recorder(tmp_path, FakeRobot)
    with TestClient(create_app(rec), base_url="http://127.0.0.1:8765") as web:

        def status():
            return web.get("/status").json()

        def wait(check):
            limit = time.monotonic() + 18
            while time.monotonic() < limit:
                data = status()
                assert data["mode"] != "error", data["message"]
                if check(data):
                    return data
                time.sleep(0.04)
            raise AssertionError((data["mode"], data["message"], data["frames"]))

        def send(op, target):
            version = status()["version"]
            reply = web.post(
                "/control",
                json={"op": op, "version": version, "task": "pick up the cube"},
                headers={"Origin": "http://127.0.0.1:8765"},
            )
            assert reply.status_code == 202, reply.text
            return wait(lambda s: s["version"] > version and s["mode"] == target)

        assert web.get("/").status_code == 200
        assert web.post("/control", json={"op": "connect", "version": 0}).status_code == 403
        send("connect", "ready")
        wait(lambda s: bool(s["jpg"]) and len(s["joints"]) == 14)
        send("start", "recording")
        wait(lambda s: s["frames"] >= 8)
        send("stop", "review")
        send("retry", "recording")
        wait(lambda s: s["frames"] >= 17)
        s1 = send("save", "ready")
        assert s1["count"] == 1
        send("start", "recording")
        wait(lambda s: s["frames"] >= 5)
        send("discard", "ready")
        send("start", "recording")
        wait(lambda s: s["frames"] >= 19)
        send("stop", "review")
        s2 = send("save", "ready")
        assert s2["count"] == 2
        send("disconnect", "offline")
    path = Path(s2["path"])
    ds = LeRobotDataset("local/" + path.name, root=path)
    assert ds.num_episodes == 2
    assert ds.num_frames == s1["frames"] + s2["frames"]
    assert ds[0]["observation.images.primary"].shape == (3, 480, 640)
    n = 0
    for f in path.rglob("*.mp4"):
        with av.open(str(f)) as v:
            n += sum(1 for frame in v.decode(video=0))
    assert n == ds.num_frames
    for f in (path / "data").rglob("*.parquet"):
        table = pq.read_table(f)
        states = np.stack(table["observation.state"].to_pylist())
        actions = np.stack(table["action"].to_pylist())
        assert states.shape == actions.shape == (len(table), 14)
        np.testing.assert_allclose(states[1:], actions[:-1])

    from lerobot.datasets.piper_rmbench.export import convert
    from lerobot.datasets.piper_rmbench.portable.piper_contract import validate
    from lerobot.datasets.piper_rmbench.preview import render

    out = tmp_path / "rmbench"
    convert(path, out, "cube")
    validate(out)
    render(out, 0, tmp_path / "preview.html")
    assert (tmp_path / "preview.html").stat().st_size > 1000


@pytest.mark.parametrize(
    "home_op, goal",
    [("home_preset", HOME_POSE), ("home_joint_zero", (0, 0, 0, 0, 0, 0, 69370))],
)
def test_record_with_follow(tmp_path, monkeypatch, home_op, goal):
    import struct
    from unittest.mock import MagicMock

    from lerobot.robots.piper import evo_alignment as evo, software_follow as sf

    # Stationary followers already at the requested goal. The leaders still have to align.
    packets = struct.pack(">7i", *goal) + bytes([0, 0, 64, 0])

    class SimulatedBus:
        def __init__(self, port, ids):
            self.port = port
            self.frames = {}
            self.packets = None

        def read(self):
            now = time.time()
            if self.port.endswith("leader"):
                val = 300 if len(self.frames) == 0 else -self.value
                self.value = val
                self.frames[0x155] = (now, struct.pack(">ii", goal[0] + val, goal[1]))
            else:
                self.frames = {
                    mid: (now, packets[i * 8 : i * 8 + 8]) for i, mid in enumerate(sf.POSE)
                }
                self.frames[sf.STATUS] = (now, bytes([1, 0, 1, 0, 0, 0, 0, 0]))
                for mid in sf.DRIVES:
                    self.frames[mid] = (now, bytes([0] * 5 + [64, 0, 0]))

        def close(self):
            pass

    monkeypatch.setattr(sf, "Monitor", SimulatedBus)
    monkeypatch.setattr(sf, "verify_ports", lambda: None)
    monkeypatch.setattr(sf, "station_limits", lambda _: [(-90000, 90000)] * 7)
    monkeypatch.setattr(sf, "LOCK", tmp_path / "lock")
    # Simulate both leadership role changes, the alignment ramp, and FC feedback.
    leaders = {s + "leader": MagicMock() for s in sf.SIDES}
    poses = {s + "leader": [6000, 0, 0, 0, 0, 0, 4000] for s in sf.SIDES}

    def joint(port, *angles):
        poses[port][:6] = angles

    def grip(port, width, *args):
        poses[port][6] = width

    for port, arm in leaders.items():
        arm.JointCtrl.side_effect = lambda *q, name=port: joint(name, *q)
        arm.GripperCtrl.side_effect = lambda *q, name=port: grip(name, *q)
    monkeypatch.setattr(evo, "connect_leader", leaders.__getitem__)
    monkeypatch.setattr(evo, "read_leader", lambda port: tuple(poses[port]))
    monkeypatch.setattr(evo, "enter_output_standby", lambda a, t, g: g())
    monkeypatch.setattr(evo, "activate_leader_joint_control", lambda a, request, t, g: request())
    monkeypatch.setattr(evo, "check_cached_follower_status", lambda a: None)
    bot = FakeRobot()
    bot.arms = {s: MagicMock() for s in sf.SIDES}
    for s in sf.SIDES:
        bot.arms[s].piper.GetCanName.return_value = s + "follower"
    rec = Recorder(tmp_path, lambda: bot)
    base = "http://127.0.0.1:8765"
    with TestClient(create_app(rec), base_url=base) as web:

        def send(op):
            data = {
                "op": op,
                "version": rec.view["version"],
                "task": "cube",
                "token": "a" * 32,
                "confirmed": True,
                "home_pose": goal,
            }
            return web.post("/control", json=data, headers={"Origin": base}).status_code

        def wait(fn, pulse=False):
            end = time.monotonic() + 9
            while not fn():
                assert time.monotonic() < end, (rec.mode, rec.message)
                if pulse:
                    assert send("pulse") == 202, rec.message
                time.sleep(0.04)

        assert send("connect") == 202
        wait(lambda: rec.mode == "ready" and bool(rec.jpg))
        assert send("follow") == 409
        assert rec.view["home_targets"][home_op] == goal
        assert send(home_op) == 202
        wait(lambda: (rec.view["follow"] or {}).get("phase") == "aligned", True)
        assert rec.view["follow"]["home_op"] == home_op
        for arm in leaders.values():
            assert arm.JointCtrl.call_count > 50
            arm.JointCtrl.assert_called_with(*goal[:6])
            arm.GripperCtrl.assert_called_with(goal[6], 500, 1, 0)
        for arm in bot.arms.values():
            arm.piper.JointCtrl.assert_called_with(*goal[:6])
            arm.piper.GripperCtrl.assert_called_with(goal[6], 500, 1, 0)
            arm.piper.JointCtrl.reset_mock()
        assert send("follow") == 202
        wait(lambda: bot.arms["left"].piper.JointCtrl.called, True)
        for arm in leaders.values():
            arm.MasterSlaveConfig.assert_called_once_with(0xFA, 0, 0, 0)
            arm.DisconnectPort.assert_called_once()
        assert send("start") == 202
        wait(lambda: rec.session.frames >= 7, True)
        assert send("halt") == 202
        wait(lambda: rec.mode == "review")
        assert send("pulse") == 409
        assert send("save") == 202
        wait(lambda: rec.mode == "ready")
        assert rec.session.count == 1 and rec.follow is None
