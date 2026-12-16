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

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.processor import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.import_utils import _piper_sdk_available

from ..robot import Robot
from ..utils import ensure_safe_goal_position
from .config_piper import PiperConfig

if TYPE_CHECKING or _piper_sdk_available:
    from piper_sdk import C_PiperInterface_V2
else:
    C_PiperInterface_V2 = None

logger = logging.getLogger(__name__)

PIPER_JOINTS = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
)
PIPER_GRIPPER = "gripper"

_MILLI_DEG_TO_RAD = math.pi / 180_000.0
_RAD_TO_MILLI_DEG = 180_000.0 / math.pi


class Piper(Robot):
    """
    AgileX Piper arm integration using piper_sdk.

    Observations and actions are six joint angles in radians plus a binary
    gripper command/state, where 0.0 is closed and 1.0 is open. When
    `use_external_commands=True`, `send_action()` is intentionally read-only so
    Piper's own leader-follower teleoperation can drive the slave arm during
    dataset recording.
    """

    config_class = PiperConfig
    name = "piper"

    def __init__(self, config: PiperConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = self.config.type
        self.piper: C_PiperInterface_V2 | None = None
        self.cameras = make_cameras_from_configs(config.cameras)
        self.logs: dict[str, float] = {}

    @property
    def motors_features(self) -> dict[str, type]:
        return {
            **{f"{joint}.pos": float for joint in PIPER_JOINTS},
            f"{PIPER_GRIPPER}.pos": float,
        }

    @property
    def camera_features(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras
        }

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self.motors_features, **self.camera_features}

    @property
    def action_features(self) -> dict[str, type]:
        return self.motors_features

    @property
    def is_connected(self) -> bool:
        return bool(self.piper is not None and self.piper.get_connect_status()) and all(
            cam.is_connected for cam in self.cameras.values()
        )

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def use_external_commands(self) -> bool:
        return self.config.use_external_commands

    @property
    def record_external_actions(self) -> bool:
        return self.config.use_external_commands and self.config.record_external_actions

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        if C_PiperInterface_V2 is None:
            raise ImportError(
                "piper_sdk is required to use the Piper robot. Install it with `pip install piper_sdk`."
            )

        self.piper = C_PiperInterface_V2(
            can_name=self.config.can_name,
            judge_flag=self.config.judge_flag,
            can_auto_init=self.config.can_auto_init,
            start_sdk_joint_limit=self.config.start_sdk_joint_limit,
            start_sdk_gripper_limit=self.config.start_sdk_gripper_limit,
        )
        self.piper.ConnectPort(can_init=self.config.can_init, piper_init=self.config.piper_init)

        for cam in self.cameras.values():
            cam.connect()

        self.configure()
        logger.info(f"{self} connected.")

    def configure(self) -> None:
        if self.piper is None or self.config.use_external_commands:
            return

        if self.config.enable_arm_on_connect:
            while not self.piper.EnablePiper():
                time.sleep(0.01)

        self.piper.ModeCtrl(
            self.config.ctrl_mode,
            self.config.move_mode,
            self.config.move_spd_rate_ctrl,
            self.config.is_mit_mode,
        )

        if self.config.move_to_initial_position_on_connect:
            self.move_to_initial_position()

    def calibrate(self) -> None:
        pass

    def move_to_initial_position(self) -> RobotAction:
        if len(self.config.initial_joint_positions_deg) != len(PIPER_JOINTS):
            raise ValueError(
                "initial_joint_positions_deg must contain exactly "
                f"{len(PIPER_JOINTS)} values, got {len(self.config.initial_joint_positions_deg)}."
            )

        action = {
            **{
                f"{joint}.pos": math.radians(joint_deg)
                for joint, joint_deg in zip(
                    PIPER_JOINTS, self.config.initial_joint_positions_deg, strict=True
                )
            },
            f"{PIPER_GRIPPER}.pos": float(self.config.initial_gripper_position),
        }
        return self.send_action(action)

    def _check_feedback(self, message, kind: str) -> None:
        limit = self.config.feedback_timeout_s
        # Piper SDK 0.6.2 copies the SocketCAN receive timestamp (Unix seconds).
        if limit is None:
            return
        timestamp = message.time_stamp
        if not 0 <= time.time() - timestamp <= limit:
            raise TimeoutError(f"{self.config.can_name}: missing or stale Piper {kind} feedback")

    def _read_joint_positions(self) -> dict[str, float]:
        if self.piper is None:
            raise ConnectionError(f"{self} is not connected.")

        message = self.piper.GetArmJointMsgs()
        self._check_feedback(message, "joint")
        joint_state = message.joint_state
        return {f"{joint}.pos": getattr(joint_state, joint) * _MILLI_DEG_TO_RAD for joint in PIPER_JOINTS}

    def _read_gripper_position(self) -> dict[str, float]:
        if self.piper is None:
            raise ConnectionError(f"{self} is not connected.")

        message = self.piper.GetArmGripperMsgs()
        self._check_feedback(message, "gripper")
        gripper_state = message.gripper_state
        if self.config.gripper_feedback_mm:
            if not self.config.use_external_commands:
                raise ValueError("Millimetre feedback requires a passive Piper reader")
            return {f"{PIPER_GRIPPER}.pos": gripper_state.grippers_angle / 1000.0}
        threshold = self.config.gripper_open_threshold
        if threshold is None:
            threshold = (self.config.gripper_closed_position + self.config.gripper_open_position) // 2
        gripper_binary = 1.0 if gripper_state.grippers_angle >= threshold else 0.0
        return {f"{PIPER_GRIPPER}.pos": gripper_binary}

    @staticmethod
    def _action_from_observation(obs: RobotObservation) -> RobotAction:
        return {
            **{f"{joint}.pos": float(obs[f"{joint}.pos"]) for joint in PIPER_JOINTS},
            f"{PIPER_GRIPPER}.pos": float(obs[f"{PIPER_GRIPPER}.pos"]),
        }

    def get_action_from_observation(self, obs: RobotObservation) -> RobotAction:
        """Return the slave arm joint state as the action for external teleop recording."""

        return self._action_from_observation(obs)

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        start = time.perf_counter()
        obs_dict: RobotObservation = {**self._read_joint_positions(), **self._read_gripper_position()}
        self.logs["read_pos_dt_s"] = time.perf_counter() - start

        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.read_latest()
            self.logs[f"read_{cam_key}_dt_s"] = time.perf_counter() - start

        return obs_dict

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        if self.piper is None:
            raise ConnectionError(f"{self} is not connected.")

        action_pos = {key: float(val) for key, val in action.items() if key.endswith(".pos")}
        missing = set(self.action_features) - set(action_pos)
        if missing:
            raise KeyError(f"Missing Piper joint action keys: {sorted(missing)}")

        if self.config.use_external_commands:
            return self._action_from_observation(action_pos)

        if self.config.max_relative_target is not None:
            present_pos = self._read_joint_positions()
            goal_present_pos = {
                f"{joint}.pos": (action_pos[f"{joint}.pos"], present_pos[f"{joint}.pos"])
                for joint in PIPER_JOINTS
            }
            safe_joint_pos = ensure_safe_goal_position(goal_present_pos, self.config.max_relative_target)
            action_pos = {**action_pos, **safe_joint_pos}

        joint_targets = [int(round(action_pos[f"{joint}.pos"] * _RAD_TO_MILLI_DEG)) for joint in PIPER_JOINTS]
        gripper_target = (
            self.config.gripper_open_position
            if action_pos[f"{PIPER_GRIPPER}.pos"] >= 0.5
            else self.config.gripper_closed_position
        )

        start = time.perf_counter()
        self.piper.JointCtrl(*joint_targets)
        self.piper.GripperCtrl(gripper_target, self.config.gripper_effort, 0x01, 0)
        self.logs["write_pos_dt_s"] = time.perf_counter() - start

        return {
            **{
                f"{joint}.pos": joint_targets[idx] * _MILLI_DEG_TO_RAD
                for idx, joint in enumerate(PIPER_JOINTS)
            },
            f"{PIPER_GRIPPER}.pos": 1.0 if gripper_target == self.config.gripper_open_position else 0.0,
        }

    @check_if_not_connected
    def disconnect(self) -> None:
        if self.piper is not None:
            if self.config.disable_arm_on_disconnect and not self.config.use_external_commands:
                print(
                    f"{self}: disabling Piper arm in {self.config.disable_arm_delay_s:g}s. "
                    "Keep clear of the robot."
                )
                time.sleep(self.config.disable_arm_delay_s)
                self.piper.DisablePiper()
            self.piper.DisconnectPort()
            self.piper = None

        for cam in self.cameras.values():
            cam.disconnect()

        logger.info(f"{self} disconnected.")
