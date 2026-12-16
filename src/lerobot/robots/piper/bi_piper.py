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

"""Record two externally teleoperated Piper followers and one shared camera."""

import time
from contextlib import ExitStack

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.processor import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected

from ..robot import Robot
from .config_piper import BiPiperConfig, PiperConfig
from .piper import Piper


class BiPiper(Robot):
    """The two leader/follower pairs control themselves. This robot only samples feedback."""

    config_class = BiPiperConfig
    name = "bi_piper"
    use_external_commands = True
    record_external_actions = True

    def __init__(self, config: BiPiperConfig):
        super().__init__(config)
        self.config = config
        self.arms = {
            side: Piper(
                PiperConfig(
                    can_name=port,
                    cameras={},
                    calibration_dir=config.calibration_dir,
                    use_external_commands=True,
                    record_external_actions=True,
                    piper_init=False,
                    gripper_feedback_mm=config.gripper_feedback_mm,
                    gripper_open_threshold=config.gripper_open_threshold,
                    feedback_timeout_s=config.feedback_timeout_s,
                )
            )
            for side, port in (("left", config.left_can_name), ("right", config.right_can_name))
        }
        self.cameras = make_cameras_from_configs(config.cameras)

    @property
    def action_features(self) -> dict[str, type]:
        return {
            f"{side}_{name}": kind
            for side, arm in self.arms.items()
            for name, kind in arm.action_features.items()
        }

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        camera = self.config.cameras["primary"]
        return {**self.action_features, "primary": (camera.height, camera.width, 3)}

    @property
    def is_connected(self) -> bool:
        return all(arm.is_connected for arm in self.arms.values()) and self.cameras["primary"].is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        try:
            for arm in self.arms.values():
                arm.connect(calibrate=False)
            self.cameras["primary"].connect()
            # SocketCAN can be up with no follower sending frames. Never record SDK defaults.
            deadline = time.monotonic() + self.config.feedback_timeout_s
            while True:
                try:
                    self._read_arms()
                    break
                except TimeoutError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)
        except BaseException:
            self.disconnect()
            raise

    def _read_arms(self) -> RobotObservation:
        return {
            f"{side}_{name}": value
            for side, arm in self.arms.items()
            for name, value in arm.get_observation().items()
        }

    def get_observation(self) -> RobotObservation:
        try:
            if not self.is_connected:
                raise ConnectionError("Both Piper followers and the primary camera must be connected")
            return {**self._read_arms(), "primary": self.cameras["primary"].read_latest()}
        except BaseException:
            self.disconnect()
            raise

    def get_action_from_observation(self, obs: RobotObservation) -> RobotAction:
        return {name: float(obs[name]) for name in self.action_features}

    def send_action(self, action: RobotAction) -> RobotAction:
        """Echo the external action for the recorder without writing to either CAN bus."""
        return self.get_action_from_observation(action)

    def disconnect(self) -> None:
        # A failed connect or a lost device must not leave the other devices open.
        with ExitStack() as stack:
            for device in (*self.arms.values(), *self.cameras.values()):
                if device.is_connected:
                    stack.callback(device.disconnect)
