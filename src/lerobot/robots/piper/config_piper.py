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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("piper")
@dataclass
class PiperConfig(RobotConfig):
    # SocketCAN interface used by piper_sdk, for example "can0".
    can_name: str = "can0"

    # When True, LeRobot only records state/action from Piper feedback and never sends control commands.
    # Use this for Piper's built-in leader-follower teleoperation.
    use_external_commands: bool = True
    record_external_actions: bool = True

    # Enable Piper before policy/replay control. Ignored when use_external_commands is True.
    enable_arm_on_connect: bool = True
    disable_arm_on_disconnect: bool = True
    disable_arm_delay_s: float = 6.0

    # Joint control mode sent before policy/replay control. Ignored when use_external_commands is True.
    ctrl_mode: int = 0x01
    move_mode: int = 0x01
    move_spd_rate_ctrl: int = 100
    is_mit_mode: int = 0x00

    # LeRobot exposes the gripper as binary: 0.0 = closed, 1.0 = open.
    # Piper SDK gripper positions are sent/read in 0.001 mm.
    gripper_closed_position: int = 0
    gripper_open_position: int = 80_000
    gripper_open_threshold: int | None = 40_000
    gripper_effort: int = 1_000

    # Initial pose for policy/replay control. Joint values are degrees and are converted to radians
    # internally before being sent through the normal Piper action path.
    move_to_initial_position_on_connect: bool = True
    initial_joint_positions_deg: list[float] = field(
        default_factory=lambda: [0.823, 0.0, 0.0, -1.152, 2.368, 7.309]
    )
    initial_gripper_position: float = 1.0

    # piper_sdk CAN/interface options.
    judge_flag: bool = True
    can_auto_init: bool = True
    can_init: bool = False
    piper_init: bool = True
    start_sdk_joint_limit: bool = False
    start_sdk_gripper_limit: bool = False

    # `max_relative_target` limits the policy/replay joint target step in radians.
    max_relative_target: float | dict[str, float] | None = None

    cameras: dict[str, CameraConfig] = field(
        default_factory=lambda: {
            "primary": OpenCVCameraConfig(
                index_or_path=12,
                fps=30,
                width=640,
                height=480,
            ),
            "wrist": OpenCVCameraConfig(
                index_or_path=6,
                fps=30,
                width=640,
                height=480,
            ),
        }
    )
