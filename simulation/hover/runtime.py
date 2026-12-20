"""Free hover with the common vehicle, RGB-D sensors and ROS bridge."""

from __future__ import annotations

import math

from simulation.engine.profile import FlightTuning, RuntimeProfile
from simulation.engine.runtime import launch
from simulation.hover.control import (
    HOVER_PLATFORM_NOMINAL_POSITION,
    HoverArmSpeedConfig,
    read_airborne_pose,
    resolve_hover_arm_speed_config,
)
from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG


DEFAULT_AIRBORNE_POSE = (*HOVER_PLATFORM_NOMINAL_POSITION, 0.0, 0.0, 0.0, 1.0)
HOVER_TUNING = FlightTuning(
    position_gains=(0.8, 0.8, 1.8),
    velocity_gains=(4.0, 4.0, 5.0),
    max_upward_acceleration=4.5,
    max_downward_acceleration=3.5,
    max_yaw_torque=1.0,
)


def _profile(
    initial_airborne_pose: tuple[float, ...] | None = None,
    hover_arm_speed: HoverArmSpeedConfig | None = None,
) -> RuntimeProfile:
    pose = DEFAULT_AIRBORNE_POSE if initial_airborne_pose is None else initial_airborne_pose
    speed = hover_arm_speed if hover_arm_speed is not None else resolve_hover_arm_speed_config()
    x, y, z, w = pose[3:]
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return RuntimeProfile(
        target_xyzyaw=(*pose[:3], yaw),
        initial_pose=pose,
        airborne=True,
        flight_tuning=HOVER_TUNING,
        arm_command_speed_rad_s=speed.command_speed_rad_s,
        arm_physics_speed_rad_s=speed.physics_speed_rad_s,
        cameras=True,
        camera_markers=False,
        # Force both RGB-D sensors on integer render ticks to prevent float32 clock drift.
        camera_update_period_s=0.0,
        synchronized_state_queue_depth=DEFAULT_PUBLISH_CONFIG.synchronized_state_queue_depth,
        camera_queue_depth=DEFAULT_PUBLISH_CONFIG.camera_queue_depth,
        camera_reliability="reliable",
        lidar=False,
    )


def main(simulation_app) -> None:
    launch(simulation_app, _profile(read_airborne_pose()))
