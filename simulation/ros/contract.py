"""Stable ROS 2 contract shared by the simulator bridge and camera publisher.

This module intentionally has no Isaac Sim or ROS imports.  Keeping topic names,
frame names, and publication defaults in one small module prevents the runtime
bridge and its tests from silently drifting apart while still allowing the
public launch entrypoint to keep its existing API.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from simulation.robot.spec import PUBLIC_GRIPPER_NAME


def validate_positive_rate(value: float, name: str = "rate") -> float:
    """Return a finite, strictly positive rate or raise ``ValueError``."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return numeric


@dataclass(frozen=True, slots=True)
class RosTopicNames:
    """Public Rflyarm ROS 2 topic names."""

    joint_command: str = "/joint_command"
    joint_states: str = "/joint_states"
    arm_command_ee_position: str = "/arm/cmd_ee_pos"
    arm_ee_position: str = "/arm/ee_pos"
    drone_command_pose: str = "/drone/cmd_pose"
    drone_pose: str = "/drone/pose"
    clock: str = "/clock"
    color_image: str = "/depth_camera/color/image_raw"
    depth_image: str = "/depth_camera/depth/image_raw"
    color_camera_info: str = "/depth_camera/color/camera_info"
    depth_camera_info: str = "/depth_camera/depth/camera_info"
    # The task interface deliberately stays small: commands and the aggregate
    # state of the optional ceiling-bulb task are carried as JSON strings.
    # Keeping these separate from the flight/arm contract avoids resurrecting
    # the collection of legacy per-variable bulb topics.
    task_command: str = "/task/command"
    task_state: str = "/task/state"


@dataclass(frozen=True, slots=True)
class RosFrameNames:
    """Frames used by the public simulator messages."""

    map: str = "map"
    flight_base: str = "flight_base"
    depth_camera_optical: str = "depth_camera_optical_frame"


@dataclass(frozen=True, slots=True)
class RosPublishConfig:
    """Default publication rates and queue depths for the ROS bridge."""

    state_hz: float = 60.0
    camera_hz: float = 30.0
    state_queue_depth: int = 10
    clock_queue_depth: int = 1
    camera_queue_depth: int = 2

    def __post_init__(self) -> None:
        validate_positive_rate(self.state_hz, "state_hz")
        validate_positive_rate(self.camera_hz, "camera_hz")
        for name, value in (
            ("state_queue_depth", self.state_queue_depth),
            ("clock_queue_depth", self.clock_queue_depth),
            ("camera_queue_depth", self.camera_queue_depth),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


TOPICS = RosTopicNames()
FRAMES = RosFrameNames()
DEFAULT_PUBLISH_CONFIG = RosPublishConfig()
ROS_NODE_NAME = "rflyarm_bridge"
GRIPPER_COMMAND_NAME = PUBLIC_GRIPPER_NAME


__all__ = [
    "DEFAULT_PUBLISH_CONFIG",
    "FRAMES",
    "GRIPPER_COMMAND_NAME",
    "ROS_NODE_NAME",
    "TOPICS",
    "RosFrameNames",
    "RosPublishConfig",
    "RosTopicNames",
    "validate_positive_rate",
]
