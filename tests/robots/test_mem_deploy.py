"""Run without CUDA, RealSense, SocketCAN, or vjepa_policy installed."""

import contextlib
import threading
import time
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
from fastapi.testclient import TestClient
from websockets.sync.server import serve

from lerobot.piper_deploy.policy_client import (
    CONTRACT,
    MODEL,
    PROTOCOL,
    SCHEMA,
    PolicyClient,
    check_actions,
    observation,
)
from lerobot.piper_deploy.policy_controller import KEYS, PolicyController, state_vector
from lerobot.piper_deploy.policy_runner import Runner
from scripts.mem_deploy import Command, create_app, read_home

HOME = read_home()
TOKEN = "abc" * 12
STATE = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 1, -0.01, 0, 0, 0, 0, 0, 0], np.float32)
RGB = np.full((480, 640, 3), [3, 4, 5], np.uint8)


def _unpack(item):
    if b"__ndarray__" in item:
        return np.ndarray(buffer=item[b"data"], dtype=item[b"dtype"], shape=item[b"shape"])
    return item


def _pack(arr):
    return {b"__ndarray__": True, b"dtype": arr.dtype.str, b"data": arr.tobytes(), b"shape": arr.shape}


@contextlib.contextmanager
def server(*, bad_step=False, metadata=None):
    # Use the actual OpenPI codec when available; it is not a runtime dependency.
    try:
        from openpi_client.msgpack_numpy import packb, unpackb
    except ImportError:
        from functools import partial

        packb = partial(msgpack.packb, default=_pack)
        unpackb = partial(msgpack.unpackb, object_hook=_unpack)
    seen = []
    schema = dict(SCHEMA, extra_training_metadata="preserve")
    meta = {
        "policy_arch": "full_history",
        "model_version": MODEL,
        "protocol": PROTOCOL,
        "action_contract": CONTRACT,
        "memory_schema": schema,
        "max_history_blocks": 5,
    }
    meta.update(metadata or {})
    schema = meta["memory_schema"]

    def handler(ws):
        ws.send(packb(meta))
        rev, last = 0, -1
        for data in ws:
            req = unpackb(data)
            seen.append(req)
            sid = req["session_id"]
            reply = {"ok": True, "session_id": sid, "episode_id": sid}
            if req["op"] == "reset":
                assert req["sampling_config"] == schema and req["instruction"] == "pass block"
                reply.update(protocol=PROTOCOL, memory_schema=schema)
            elif req["op"] == "append":
                assert req["base_revision"] == rev
                last = req["blocks"][-1]["block_id"]
                rev += 1
            elif req["op"] == "infer":
                assert req["expected_revision"] == rev
                actions = np.repeat(STATE[None, :], 32, axis=0)
                actions[16:, 0] = 1.23
                if schema.get("gripper_unit") == "mm":
                    actions[:, [6, 13]] = [57.375, 42.125]
                reply.update(decision_step=last * 4 + int(bad_step), actions=actions)
            else:
                assert req["op"] == "close"
                reply.update(closed=True)
            ws.send(packb(dict(reply, cache_revision=rev, last_block_id=last)))

    with serve(handler, "127.0.0.1", 0, compression=None, max_size=4 * 1024**2) as srv:
        thread = threading.Thread(target=srv.serve_forever)
        thread.start()
        try:
            yield srv.socket.getsockname()[1], seen
        finally:
            srv.shutdown()
            thread.join(timeout=2)


def test_websocket_history_and_rgb():
    with server() as (port, seen), contextlib.closing(PolicyClient(port)) as policy:
        policy.start("pass block", 32)
        previous = None
        pending = []
        for step in range(0, 17, 4):
            block, previous = observation(step, RGB + step, STATE, previous)
            pending.append(block)
            if step % 16 == 0:
                actions = policy.plan(pending, step)
                np.testing.assert_array_equal(actions[0], STATE)
                pending = []
    assert [r["op"] for r in seen] == ["reset", "append", "infer", "append", "infer", "close"]
    assert [r["request_id"] for r in seen[:-1]] == ["1", "2", "3", "4", "5"]
    blocks = seen[1]["blocks"] + seen[3]["blocks"]
    assert [b["frame_indices"] for b in blocks] == [[0, 0], [0, 4], [4, 8], [8, 12], [12, 16]]
    for block in blocks:
        np.testing.assert_array_equal(block["state"], STATE)
        image = block["images"]["cam_head"]
        assert image.shape == (2, 240, 320, 3) and image.dtype == np.uint8
        for i, index in enumerate(block["frame_indices"]):
            np.testing.assert_array_equal(image[i, 0, 0], RGB[0, 0] + index)


def test_reject_wrong_policy_capacity_and_ack():
    for metadata in (
        {"protocol": "rmbench_memory_moe_action_v1"},
        {"max_history_blocks": 4},
        {"memory_schema": dict(SCHEMA, gripper_unit="unknown")},
        {"memory_schema": dict(SCHEMA, cameras=["cam_head", "wrist"])},
    ):
        with server(metadata=metadata) as (port, seen), pytest.raises(ValueError):
            PolicyClient(port).start("pass block", 32)
        assert not seen
    with (
        server(metadata={"memory_schema": dict(SCHEMA, gripper_unit="mm")}) as (port, _),
        contextlib.closing(PolicyClient(port)) as client,
    ):
        client.start("pass block", 32)
        assert client.gripper_unit == "mm"
        measured = STATE.copy()
        measured[[6, 13]] = [69.37, 41.5]
        answer = client.plan([observation(0, RGB, measured, None)[0]], 0)
        np.testing.assert_allclose(answer[0, [6, 13]], [57.375, 42.125])
    with server(bad_step=True) as (port, _), contextlib.closing(PolicyClient(port)) as client:
        client.start("pass block", 32)
        with pytest.raises(RuntimeError, match="过期"):
            client.plan([observation(0, RGB, STATE, None)[0]], 0)


def test_bad_vectors():
    for val in (np.nan, np.inf, 1.1, -0.1):
        actions = np.zeros((32, 14), np.float32)
        actions[-1, 13] = val
        with pytest.raises(ValueError):
            check_actions(actions)
    with pytest.raises(ValueError):
        check_actions(np.zeros((16, 14), np.float32))
    assert KEYS[0] == "left_joint_1.pos" and KEYS[6] == "left_gripper.pos" and KEYS[-1] == "right_gripper.pos"
    np.testing.assert_array_equal(state_vector(dict(reversed(list(zip(KEYS, STATE, strict=True))))), STATE)


class Robot:
    def __init__(self):
        self.cameras = {"primary": SimpleNamespace(read_latest=lambda max_age_ms: RGB)}
        self.connected = False

    def connect(self, calibrate):
        assert not calibrate
        self.connected = True

    def get_observation(self):
        assert self.connected
        return dict(zip(KEYS, STATE, strict=True), primary=RGB)

    def disconnect(self):
        self.connected = False


class Controller:
    def __init__(self, robot, home, guard):
        assert robot.connected and home == HOME
        self.phase = "homing"
        self.guard = guard
        self.log = []

    def execute(self, action, *, gripper_unit="binary"):
        assert gripper_unit in ("binary", "mm")
        self.guard()
        self.log.append(action.copy())

    def poll(self):
        self.guard()
        self.phase = "ready"

    def close(self):
        self.phase = "closed"


def cmd(runner, op, **opts):
    args = {
        "version": runner.view["version"],
        "token": TOKEN,
        "confirmed": True,
        "home": HOME,
        "steps": 32,
        "task": "pass block",
    }
    runner.command(Command(op=op, **(args | opts)))


def tick(runner):
    runner.tick(preview=not runner.jpg)
    runner.publish()


@contextlib.contextmanager
def station(factory, live=False):
    robot = Robot()
    r = Runner(factory, HOME, allow_motion=live, robot_factory=lambda: robot, controller_factory=Controller)
    try:
        cmd(r, "connect")
        tick(r)
        if live:
            cmd(r, "home")
            tick(r)
            assert r.controller is None
            cmd(r, "pulse")
            tick(r)
            assert r.mode == "armed"
        yield r
    finally:
        r.finish("test")
        r._disconnect()
        r.worker.shutdown(wait=True)


def test_shadow_and_confirmation():
    with server() as (port, _), station(lambda: PolicyClient(port)) as r:
        with pytest.raises(ValueError):
            cmd(r, "home")
        cmd(r, "predict", steps=1)
        tick(r)
        if r.mode == "starting":
            r.future.result(timeout=3)
            tick(r)
        r.future.result(timeout=3)
        tick(r)
        assert r.controller is None and r.mode == "preview" and r.queries == 1
        np.testing.assert_array_equal(r.predicted, STATE)
    with station(None, True) as r:
        with pytest.raises(ValueError):
            cmd(r, "execute", confirmed=False)
        with pytest.raises(ValueError):
            cmd(r, "execute", token="x" * 32)


def test_closed_loop_sends_first_half_only():
    with server() as (port, seen), station(lambda: PolicyClient(port), True) as r:
        control = r.controller
        cmd(r, "execute")
        for _ in range(40):
            cmd(r, "pulse")
            tick(r)
            if r.future:
                r.future.result(timeout=3)
            if r.mode == "preview":
                break
        assert r.step == 32 and r.queries == 2
        np.testing.assert_array_equal(control.log, np.tile(STATE, (32, 1)))
        assert control.phase == "closed"
        assert [q["decision_step"] for q in seen if q["op"] == "infer"] == [0, 16]


def test_expired_plan_and_revocation():
    with server() as (port, _), station(lambda: PolicyClient(port), True) as r:
        control = r.controller
        cmd(r, "execute")
        tick(r)
        if r.mode == "starting":
            r.future.result(timeout=3)
            tick(r)
        r.future.result(timeout=3)
        r.sent -= 1
        with pytest.raises(TimeoutError):
            tick(r)
        cmd(r, "stop")
        with pytest.raises(RuntimeError):
            control.guard()
        tick(r)
        assert not control.log and r.controller is None
    with station(None, True) as r:
        r.deadline = 0
        with pytest.raises(RuntimeError):
            tick(r)
        with pytest.raises(ValueError):
            cmd(r, "pulse")


def test_pause_rebuilds_session():
    with server() as (port, first), server() as (port2, second):
        ports = iter([port, port2])
        with station(lambda: PolicyClient(next(ports)), True) as r:
            controller = r.controller
            cmd(r, "execute", steps=3)
            tick(r)
            for _ in range(2 if r.mode == "starting" else 1):
                r.future.result(timeout=3)
                tick(r)
            cmd(r, "pause")
            tick(r)
            assert r.mode == "paused" and len(controller.log) == 1
            cmd(r, "resume")
            tick(r)
            for _ in range(2 if r.mode == "starting" else 1):
                r.future.result(timeout=3)
                tick(r)
            tick(r)
            assert r.mode == "preview" and len(controller.log) == 3
            assert first[0]["session_id"] != second[0]["session_id"]


def test_controller_double_validation_and_units():
    sent = []
    driver = PolicyController.__new__(PolicyController)
    driver.hw = SimpleNamespace(
        GRIPPER_STEP_UM=12000,
        AbsoluteTargets=SimpleNamespace(max_catch_up_step_mdeg=2500, max_lead_mdeg=5000),
    )
    driver.guard = lambda: None
    driver.phase = "ready"
    driver.tick = time.monotonic()
    driver.limits = dict.fromkeys(["left", "right"], [(-90000, 90000)] * 6 + [(0, 70000)])
    driver.last = driver.actual = dict.fromkeys(["left", "right"], (0,) * 6 + (35000,))

    def arm(side):
        return SimpleNamespace(
            JointCtrl=lambda *a: sent.append((side, a)), GripperCtrl=lambda *a: sent.append((side, a))
        )

    driver.arms = {s: arm(s) for s in ("left", "right")}
    action = np.zeros(14, np.float32)
    action[0] = np.deg2rad(1)
    action[6] = 1
    action[7] = np.deg2rad(-7)
    with pytest.raises(RuntimeError):
        driver.execute(action)
    assert not sent
    action[7] = np.deg2rad(-1)
    driver.execute(action)
    assert [x[1][0] for x in sent] == [1000, 47000, -1000, 23000]
    sent.clear()
    action[[6, 13]] = [45.125, 29.75]
    driver.execute(action, gripper_unit="mm")
    assert [x[1][0] for x in sent] == [1000, 45125, -1000, 29750]


def test_web_same_origin_and_read_only():
    runner = Runner(None, HOME, robot_factory=Robot)
    origin = "http://127.0.0.1:8766"
    with TestClient(create_app(runner), base_url=origin) as web:
        assert "PiPER" in web.get("/").text
        start = {"op": "connect", "version": 0}
        assert web.post("/control", json=start).status_code == 403
        headers = {"Origin": origin}
        assert web.post("/control", json=start, headers=headers).status_code == 202
        end = time.monotonic() + 3
        while time.monotonic() < end:
            state = web.get("/status").json()
            if state["jpg"]:
                break
            time.sleep(0.03)
        assert state["mode"] == "preview" and len(state["state"]) == 14 and state["jpg"]
        home = {"op": "home", "version": state["version"], "token": TOKEN, "home": HOME, "confirmed": True}
        assert web.post("/control", json=home, headers=headers).status_code == 409
        assert web.post("/control", json={"op": "stop"}, headers=headers).status_code == 202


def test_socket_loss_mid_plan_discards_remaining_actions():
    with server() as (port, _), station(lambda: PolicyClient(port), True) as r:
        cmd(r, "execute")
        tick(r)
        for _ in range(2 if r.mode == "starting" else 1):
            r.future.result(timeout=3)
            tick(r)
        r.client.ws.close()
        with pytest.raises(ConnectionError):
            tick(r)
        assert len(r.controller.log) == 1


def test_stop_during_inference_never_delivers_late_result():
    waiting = threading.Event()
    release = threading.Event()

    class Slow:
        gripper_unit = "binary"
        connected = True

        def start(self, *args):
            pass

        def plan(self, *args):
            waiting.set()
            release.wait(timeout=2)
            return np.zeros((32, 14), np.float32)

        def close(self):
            self.connected = False

    with station(Slow, True) as r:
        control = r.controller
        cmd(r, "execute")
        tick(r)
        if r.mode == "starting":
            r.future.result(timeout=2)
            tick(r)
        assert waiting.wait(timeout=1)
        cmd(r, "stop")
        tick(r)
        release.set()
        tick(r)
        assert not control.log and r.controller is None and r.future is None


@pytest.mark.parametrize("occupied", [True, False])
def test_station_boot_and_drive_loss(monkeypatch, occupied):
    # Inject only the SDK, feedback parser and time. Exercise the real station state machine.
    from lerobot.piper_deploy import policy_controller

    clock = [0.0]
    monkeypatch.setattr(
        policy_controller, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0])
    )
    calls = []
    enabled = [False]

    class Monitor:
        def __init__(self, port, ids):
            assert port in ("leftfollower", "rightfollower")
            self.frames = dict.fromkeys(range(4), (0, b"\x00" * 6 + b"\x40\x00"))
            if occupied:
                self.frames[99] = (0, b"")

        def read(self):
            pass

        def close(self):
            calls.append("close")

    def enable(*args):
        calls.append("enable")
        enabled[0] = True

    def mock_arm(side):
        return SimpleNamespace(
            GetCanName=lambda: side + "follower",
            MotionCtrl_2=lambda *args: calls.append("mode"),
            EnableArm=enable,
            JointCtrl=lambda *args: calls.append((side, args)),
            GripperCtrl=lambda width, *args: calls.append(("gripper", width)),
        )

    class Ramp:
        def __init__(self, start, goal, tick):
            assert goal == HOME
            self.goal_sent = None
            self.elapsed = self.duration = 0

        def advance(self, tick, actual, stamp):
            return None if self.goal_sent else actual

    hw = SimpleNamespace(
        Monitor=Monitor,
        MAX_GAP=0.18,
        POSE=(0, 1, 2, 3),
        STATUS=4,
        DRIVES=(5,),
        TARGET=(99,),
        feedback=lambda *a: (HOME, True, (enabled[0],) * 6),
        pose_limit_issue=lambda *a: None,
        station_limits=lambda s: [(-180000, 180000)] * 6 + [(0, 70000)],
        SPEED_RATIO=20,
        POSE_TOLERANCE_RAW=4000,
        HomeReturn=Ramp,
        AbsoluteTargets=SimpleNamespace(max_lead_mdeg=5000),
    )
    robot = SimpleNamespace(arms={s: SimpleNamespace(piper=mock_arm(s)) for s in ("left", "right")})
    with contextlib.closing(
        PolicyController(robot, HOME, lambda: None, hw=hw, acquire=lambda *a: None)
    ) as controller:
        for _ in range(5):
            clock[0] += 0.05
            controller.poll()
        assert calls == []
        if occupied:
            with pytest.raises(RuntimeError, match="控制源"):
                controller.poll()
                clock[0] += 0.1
                controller.poll()
            assert calls == []
        else:
            for _ in range(30):
                clock[0] += 0.05
                controller.poll()
            assert controller.phase == "ready"
            assert "enable" in calls and ("left", HOME[:6]) in calls and ("right", HOME[:6]) in calls
            count = len(calls)
            enabled[0] = False
            with pytest.raises(RuntimeError, match="丢失"):
                controller.poll()
            assert len(calls) == count
    assert calls[-2:] == ["close", "close"]
