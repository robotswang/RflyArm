"""Stable ROS 2 contract shared by the simulator bridge and camera publisher.

This module intentionally has no Isaac Sim or ROS imports.  Keeping topic names,
frame names, and publication defaults in one small module prevents the runtime
bridge and its tests from silently drifting apart while still allowing the
public launch entrypoint to keep its existing API.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from rflyarm.core.robot_spec import PUBLIC_GRIPPER_NAME
from rflyarm.core.timing import CAMERA_HZ, STATE_HZ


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
    arm_command_joint_velocity: str = "/arm/cmd_joint_vel"
    arm_joint_velocity: str = "/arm/joint_velocity"
    arm_command_ee_position: str = "/arm/cmd_ee_pos"
    arm_ee_position: str = "/arm/ee_pos"
    # Additional measured TCP feedback expressed in the world frame.  Cartesian
    # commands remain flight-base-relative on ``arm_command_ee_position``.
    arm_ee_world_position: str = "/arm/ee_pos_world"
    drone_command_pose: str = "/drone/cmd_pose"
    drone_command_velocity: str = "/drone/cmd_vel"
    drone_pose: str = "/drone/pose"
    # Both vectors use map/world coordinates. The controller's internal state
    # retains body angular velocity; the bridge converts it at the ROS boundary.
    drone_velocity: str = "/drone/velocity"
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
    task_state: str = "/task/states"


@dataclass(frozen=True, slots=True)
class RosFrameNames:
    """Frames used by the public simulator messages."""

    map: str = "map"
    flight_base: str = "flight_base"
    depth_camera_optical: str = "depth_camera_optical_frame"


@dataclass(frozen=True, slots=True)
class RosPublishConfig:
    """Default publication rates and queue depths for the ROS bridge."""

    state_hz: float = float(STATE_HZ)
    camera_hz: float = float(CAMERA_HZ)
    # State topics carry a periodic snapshot of the newest truth, so a backlog
    # is never useful for a controller: one that falls behind wants the current
    # joint angles, not the ones from 200 ms ago.  Depth 1 makes the publisher
    # overwrite instead of queue, which bounds latency under a slow subscriber.
    state_queue_depth: int = 1
    # Pose, joint and velocity feedback feed
    # consumers that pair topics by *exact* timestamp: the IL recorder's frame
    # joiner and the ACT deployment safety gate.  A RELIABLE KEEP_LAST(1)
    # publisher overwrites an unacknowledged sample as soon as the next one is
    # produced, so a subscriber that is briefly busy loses that stamp for good
    # and the pairing fails. These streams keep a queue on both ends.
    synchronized_state_queue_depth: int = 10
    clock_queue_depth: int = 1
    # Commands are edge-triggered events, not state.  They must queue: the
    # bridge drains its callbacks once per simulation step, so two commands
    # arriving inside one step would otherwise be silently dropped.
    command_queue_depth: int = 10
    # Velocity commands are a stream of replaceable setpoints, not events.
    velocity_command_queue_depth: int = 1
    camera_queue_depth: int = 2

    def __post_init__(self) -> None:
        validate_positive_rate(self.state_hz, "state_hz")
        validate_positive_rate(self.camera_hz, "camera_hz")
        for name, value in (
            ("state_queue_depth", self.state_queue_depth),
            ("synchronized_state_queue_depth", self.synchronized_state_queue_depth),
            ("clock_queue_depth", self.clock_queue_depth),
            ("command_queue_depth", self.command_queue_depth),
            ("velocity_command_queue_depth", self.velocity_command_queue_depth),
            ("camera_queue_depth", self.camera_queue_depth),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


TOPICS = RosTopicNames()
FRAMES = RosFrameNames()
DEFAULT_PUBLISH_CONFIG = RosPublishConfig()
ROS_NODE_NAME = "rflyarm_bridge"
GRIPPER_COMMAND_NAME = PUBLIC_GRIPPER_NAME
# ``JointState.position`` for this name is normalized to [-1, 1] at the ROS
# boundary; the simulator's internal master-joint target remains radians.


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
