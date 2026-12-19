"""Standard flight and fixed-platform simulation profiles."""

from __future__ import annotations

import os

from simulation.config import (
    FLIGHT_TARGET_XY,
    TAKEOFF_ALTITUDE_M,
    cameras_enabled,
    lidar_enabled,
)
from simulation.engine.profile import RuntimeProfile
from simulation.engine.runtime import launch, run_scene


FIXED_PLATFORM_ENV = "RFLYARM_REMOVE_BULB_FIXED_PLATFORM"
FIXED_PLATFORM_POSE_XYZW = (0.06, -0.2, 7.751665, 0.0, 0.0, 0.0, 1.0)


def _profile(initial_pose=None) -> RuntimeProfile:
    return RuntimeProfile(
        target_xyzyaw=(*FLIGHT_TARGET_XY, TAKEOFF_ALTITUDE_M, 0.0),
        initial_pose=initial_pose,
        cameras=cameras_enabled(),
        lidar=lidar_enabled(),
    )


def run_simulator(simulation_app, sim, scene, ceiling_bulb, platform_lock_joint) -> None:
    """Run an already initialized, initially locked scene."""

    run_scene(simulation_app, sim, scene, ceiling_bulb, platform_lock_joint, _profile())


def main(simulation_app) -> None:
    pose = FIXED_PLATFORM_POSE_XYZW if os.environ.get(FIXED_PLATFORM_ENV) == "1" else None
    launch(simulation_app, _profile(pose))
