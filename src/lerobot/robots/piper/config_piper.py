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


def default_piper_cameras() -> dict[str, CameraConfig]:
    return {"primary": OpenCVCameraConfig(index_or_path=12, fps=30, width=640, height=480)}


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

    # Millimetre feedback is opt-in for passive capture. Legacy controllers use binary commands.
    gripper_feedback_mm: bool = False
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

    # Optional age limit for SocketCAN feedback. Disabled for existing single-arm setups.
    feedback_timeout_s: float | None = None
    cameras: dict[str, CameraConfig] = field(default_factory=default_piper_cameras)


@RobotConfig.register_subclass("bi_piper")
@dataclass
class BiPiperConfig(RobotConfig):
    """Two independent built-in leader/follower pairs, observed on their follower buses."""

    left_can_name: str = "can0"
    right_can_name: str = "can1"
    use_external_commands: bool = True
    record_external_actions: bool = True
    gripper_feedback_mm: bool = False
    gripper_open_threshold: int = 40_000
    feedback_timeout_s: float = 1.0
    cameras: dict[str, CameraConfig] = field(default_factory=default_piper_cameras)

    def __post_init__(self):
        super().__post_init__()
        ports = (self.left_can_name, self.right_can_name)
        if any(not port or any(char.isspace() for char in port) for port in ports) or ports[0] == ports[1]:
            raise ValueError("bi_piper needs two distinct CAN interfaces")
        if not self.use_external_commands or not self.record_external_actions:
            raise ValueError("bi_piper only supports external leader/follower recording")
        if set(self.cameras) != {"primary"}:
            raise ValueError("bi_piper requires one shared primary camera")
        if not 0 < self.feedback_timeout_s < float("inf"):
            raise ValueError("feedback_timeout_s must be finite and positive")
