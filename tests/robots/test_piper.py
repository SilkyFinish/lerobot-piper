#!/usr/bin/env python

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

import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lerobot.robots.piper import PIPER_GRIPPER, PIPER_JOINTS, BiPiper, BiPiperConfig, Piper, PiperConfig
from lerobot.robots.utils import make_robot_from_config


class FakePiperSDK:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.connected = False
        self.EnablePiper = MagicMock(return_value=True)
        self.ModeCtrl = MagicMock()
        self.JointCtrl = MagicMock()
        self.GripperCtrl = MagicMock()
        self.DisablePiper = MagicMock()
        self.DisconnectPort = MagicMock(side_effect=self._disconnect)
        self._joint_milli_degrees = [1000, 2000, -3000, 4000, -5000, 6000]
        self._gripper_milli_mm = 80_000

    def ConnectPort(self, *args, **kwargs):  # noqa: N802 - Piper SDK method name
        self.connected = True
        self.connect_args = args
        self.connect_kwargs = kwargs

    def get_connect_status(self):
        return self.connected

    def _disconnect(self):
        self.connected = False

    def GetArmJointMsgs(self):  # noqa: N802 - Piper SDK method name
        return SimpleNamespace(
            time_stamp=time.time(),
            joint_state=SimpleNamespace(**dict(zip(PIPER_JOINTS, self._joint_milli_degrees, strict=True))),
        )

    def GetArmGripperMsgs(self):  # noqa: N802 - Piper SDK method name
        return SimpleNamespace(
            time_stamp=time.time(),
            gripper_state=SimpleNamespace(
                grippers_angle=self._gripper_milli_mm,
            ),
        )


@pytest.fixture
def sdk(monkeypatch):
    instances = []

    def _factory(*args, **kwargs):
        instance = FakePiperSDK(*args, **kwargs)
        instances.append(instance)
        return instance

    monkeypatch.setattr("lerobot.robots.piper.piper.C_PiperInterface_V2", _factory)
    return instances


def test_external_recording_is_read_only_and_uses_radians(sdk):
    robot = Piper(PiperConfig(can_name="can-test", cameras={}))
    robot.connect()

    fake = sdk[0]
    fake.EnablePiper.assert_not_called()
    fake.ModeCtrl.assert_not_called()

    obs = robot.get_observation()
    assert obs["joint_1.pos"] == pytest.approx(math.radians(1.0))
    assert obs["joint_3.pos"] == pytest.approx(math.radians(-3.0))
    assert list(obs)[-1] == f"{PIPER_GRIPPER}.pos"
    assert obs["gripper.pos"] == 1.0

    action = robot.get_action_from_observation(obs)
    sent = robot.send_action(action)

    assert sent == action
    fake.JointCtrl.assert_not_called()
    fake.GripperCtrl.assert_not_called()

    robot.disconnect()
    assert not robot.is_connected


def test_policy_control_sends_joint_targets_in_milli_degrees(sdk):
    robot = Piper(
        PiperConfig(
            cameras={},
            use_external_commands=False,
            max_relative_target=None,
            disable_arm_on_disconnect=False,
        )
    )
    robot.connect()

    fake = sdk[0]
    fake.EnablePiper.assert_called_once()
    fake.ModeCtrl.assert_called_once_with(0x01, 0x01, 100, 0x00)
    fake.JointCtrl.assert_called_once_with(823, 0, 0, -1152, 2368, 7309)
    fake.GripperCtrl.assert_called_once_with(80_000, 1_000, 0x01, 0)
    fake.JointCtrl.reset_mock()
    fake.GripperCtrl.reset_mock()

    action = {
        **{f"{joint}.pos": math.radians(i) for i, joint in enumerate(PIPER_JOINTS, 1)},
        "gripper.pos": 1.0,
    }
    sent = robot.send_action(action)

    fake.JointCtrl.assert_called_once_with(1000, 2000, 3000, 4000, 5000, 6000)
    fake.GripperCtrl.assert_called_once_with(80_000, 1_000, 0x01, 0)
    assert sent == pytest.approx(action)

    robot.disconnect()


def test_default_piper_records_only_primary(sdk, monkeypatch):
    cfg = PiperConfig(can_name="can-test")
    assert list(cfg.cameras) == ["primary"]
    main = cfg.cameras["primary"]
    assert (main.width, main.height, main.fps) == (640, 480, 30)
    camera = MagicMock(is_connected=True)
    monkeypatch.setattr("lerobot.robots.piper.piper.make_cameras_from_configs", lambda _: {"primary": camera})
    robot = Piper(cfg)
    robot.connect()
    try:
        obs = robot.get_observation()
        assert obs["primary"] is camera.read_latest.return_value
        assert "wrist" not in obs
        action = robot.get_action_from_observation(obs)
        assert len(action) == 7
        assert robot.send_action(action) == action
        sdk[0].JointCtrl.assert_not_called()
        sdk[0].GripperCtrl.assert_not_called()
    finally:
        robot.disconnect()
    camera.disconnect.assert_called_once()


@pytest.fixture
def primary(monkeypatch):
    camera = MagicMock(is_connected=False)
    camera.connect.side_effect = lambda: setattr(camera, "is_connected", True)
    camera.disconnect.side_effect = lambda: setattr(camera, "is_connected", False)
    monkeypatch.setattr(
        "lerobot.robots.piper.bi_piper.make_cameras_from_configs", lambda _: {"primary": camera}
    )
    return camera


def test_dual_shared_camera_and_passive_feedback(sdk, primary):
    robot = make_robot_from_config(BiPiperConfig(left_can_name="can2", right_can_name="can4"))
    assert isinstance(robot, BiPiper)
    assert robot.name == "bi_piper" and robot.record_external_actions
    assert list(robot.config.cameras) == ["primary"]
    with robot:
        assert [arm.kwargs["can_name"] for arm in sdk] == ["can2", "can4"]
        assert all(not arm.connect_kwargs["piper_init"] for arm in sdk)
        sdk[1]._joint_milli_degrees[0] = -90000
        sdk[1]._gripper_milli_mm = 0
        obs = robot.get_observation()
        assert list(obs) == list(robot.observation_features)
        assert obs["primary"] is primary.read_latest.return_value
        primary.connect.assert_called_once()
        primary.read_latest.assert_called_once()
        action = robot.get_action_from_observation(obs)
        assert list(action) == list(robot.action_features)
        assert list(action) == [
            f"{side}_{m}.pos" for side in ("left", "right") for m in (*PIPER_JOINTS, "gripper")
        ]
        assert action["left_joint_1.pos"] == pytest.approx(math.radians(1))
        assert action["right_joint_1.pos"] == pytest.approx(-math.pi / 2)
        assert action["left_gripper.pos"] == 1 and action["right_gripper.pos"] == 0
        assert robot.send_action(action) == action
    primary.disconnect.assert_called_once()
    for arm in sdk:
        for method in (arm.EnablePiper, arm.ModeCtrl, arm.JointCtrl, arm.GripperCtrl, arm.DisablePiper):
            method.assert_not_called()
        arm.DisconnectPort.assert_called_once()


@pytest.mark.parametrize(
    "invalid",
    [
        {"right_can_name": "can0"},
        {"left_can_name": ""},
        {"use_external_commands": False},
        {"record_external_actions": False},
        {"cameras": {}},
        {"feedback_timeout_s": 0},
    ],
)
def test_dual_invalid_config(invalid):
    with pytest.raises(ValueError):
        BiPiperConfig(**invalid)


def test_dual_connect_failure_releases_first_arm(sdk, primary, monkeypatch):
    connect = FakePiperSDK.ConnectPort

    def fail_right(arm, **kwargs):
        if arm.kwargs["can_name"] == "can1":
            raise OSError("right unavailable")
        connect(arm, **kwargs)

    monkeypatch.setattr(FakePiperSDK, "ConnectPort", fail_right)
    robot = BiPiper(BiPiperConfig())
    with pytest.raises(OSError, match="right unavailable"):
        robot.connect()
    sdk[0].DisconnectPort.assert_called_once()
    primary.connect.assert_not_called()
    assert not robot.is_connected


def test_dual_missing_initial_feedback(sdk, primary, monkeypatch):
    monkeypatch.setattr(FakePiperSDK, "GetArmJointMsgs", lambda _: SimpleNamespace(time_stamp=0))
    robot = BiPiper(BiPiperConfig(feedback_timeout_s=0.01))
    with pytest.raises(TimeoutError, match="can0.*joint"):
        robot.connect()
    primary.disconnect.assert_called_once()
    assert not any(arm.connected for arm in sdk)


def test_dual_stale_gripper_stops_recording(sdk, primary):
    robot = BiPiper(BiPiperConfig())
    robot.connect()
    sdk[1].GetArmGripperMsgs = MagicMock(return_value=SimpleNamespace(time_stamp=time.time() - 3))
    with pytest.raises(TimeoutError, match="can1.*gripper"):
        robot.get_observation()
    primary.disconnect.assert_called_once()
    assert not any(arm.connected for arm in sdk)


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("bash") is None, reason="Bash recording script")
def test_piper_record_entrypoint(tmp_path):
    # Only the argument dumper is on PATH. This test must never start hardware.
    stub = tmp_path / "lerobot-record"
    stub.write_text("#!/bin/bash\n" + 'printf "%s\\n" "$@"\n')
    stub.chmod(0o700)
    script = Path(__file__).resolve().parents[2] / "scripts/record_piper.sh"

    def run(*options, **env):
        return subprocess.run(
            [
                shutil.which("bash"),
                str(script),
                *options,
                str(tmp_path / "raw"),
                "handover",
                "move the tape",
                "2",
                "8",
            ],
            env={"PATH": str(tmp_path), **env},
            text=True,
            capture_output=True,
            check=False,
        )

    single = run(PIPER_CAN="can5")
    assert single.returncode == 0, single.stderr
    assert single.stdout.splitlines()[:2] == ["--robot.type=piper", "--robot.can_name=can5"]
    dual = run("--dual", PIPER_LEFT_CAN="can3", PIPER_RIGHT_CAN="can7")
    assert dual.returncode == 0, dual.stderr
    args = dual.stdout.splitlines()
    assert args[:3] == ["--robot.type=bi_piper", "--robot.left_can_name=can3", "--robot.right_can_name=can7"]
    assert "--robot.record_external_actions=true" in args and "--robot.use_external_commands=true" in args
    assert "--dataset.single_task=move the tape" in args and "--dataset.num_episodes=2" in args
    assert "--dataset.push_to_hub=false" in args
    assert [x for x in args if x.startswith("--robot.cameras=")] == [
        "--robot.cameras={primary: {type: opencv, index_or_path: 8, fps: 30, width: 640, height: 480}}"
    ]
    assert not any(x.startswith(("--policy", "--teleop")) for x in args)
    assert run("--dual", PIPER_LEFT_CAN="can1").returncode == 2
    assert run("--duel").returncode == 2


def test_dual_mm_feedback_preserves_both_apertures(sdk, primary):
    robot = make_robot_from_config(
        BiPiperConfig(left_can_name="can2", right_can_name="can4", gripper_feedback_mm=True)
    )
    with robot:
        for width in (69370, 45125, 39750, 0):
            sdk[0]._gripper_milli_mm = width
            sdk[1]._gripper_milli_mm = 32567
            obs = robot.get_observation()
            assert obs["left_gripper.pos"] == pytest.approx(width / 1000)
            assert obs["right_gripper.pos"] == pytest.approx(32.567)
