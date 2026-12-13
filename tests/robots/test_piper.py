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
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lerobot.robots.piper import PIPER_GRIPPER, PIPER_JOINTS, Piper, PiperConfig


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

    def ConnectPort(self, *args, **kwargs):
        self.connected = True
        self.connect_args = args
        self.connect_kwargs = kwargs

    def get_connect_status(self):
        return self.connected

    def _disconnect(self):
        self.connected = False

    def GetArmJointMsgs(self):
        return SimpleNamespace(
            joint_state=SimpleNamespace(
                **{joint: value for joint, value in zip(PIPER_JOINTS, self._joint_milli_degrees, strict=True)}
            )
        )

    def GetArmGripperMsgs(self):
        return SimpleNamespace(
            gripper_state=SimpleNamespace(
                grippers_angle=self._gripper_milli_mm,
            )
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
    robot = Piper(PiperConfig(can_name="can-test"))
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
