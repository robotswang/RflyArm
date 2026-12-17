"""Compatibility entry point for the authored scene and fixed-platform IL."""

from __future__ import annotations

import math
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
IL_PLATFORM_DX_ENV = "RFLYARM_IL_PLATFORM_DX_M"
IL_PLATFORM_DY_ENV = "RFLYARM_IL_PLATFORM_DY_M"
IL_PLATFORM_DX_RANGE_M = (-0.03, 0.03)
IL_PLATFORM_DY_RANGE_M = (-0.05, 0.05)


def _fixed_platform_pose_from_environment(environment=None) -> tuple[float, ...]:
    """Return the fixed platform pose with an optional IL-only XY offset.

    The two offset variables form one atomic configuration: either neither is
    present (the legacy fixed pose is returned unchanged), or both must contain
    finite metre values inside the collection workspace.
    """

    environment = os.environ if environment is None else environment
    dx_text = environment.get(IL_PLATFORM_DX_ENV)
    dy_text = environment.get(IL_PLATFORM_DY_ENV)
    if dx_text is None and dy_text is None:
        return FIXED_PLATFORM_POSE_XYZW
    if dx_text is None or dy_text is None:
        raise RuntimeError(f"{IL_PLATFORM_DX_ENV} and {IL_PLATFORM_DY_ENV} must be set together")

    parsed = []
    for name, text, bounds in (
        (IL_PLATFORM_DX_ENV, dx_text, IL_PLATFORM_DX_RANGE_M),
        (IL_PLATFORM_DY_ENV, dy_text, IL_PLATFORM_DY_RANGE_M),
    ):
        try:
            value = float(text)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"{name} must be a finite number in metres") from error
        if not math.isfinite(value):
            raise RuntimeError(f"{name} must be a finite number in metres")
        lower, upper = bounds
        if value < lower or value > upper:
            raise RuntimeError(f"{name} must be in [{lower:.3f}, {upper:.3f}] m, got {value!r}")
        parsed.append(value)

    dx, dy = parsed
    x, y, z, qx, qy, qz, qw = FIXED_PLATFORM_POSE_XYZW
    return (x + dx, y + dy, z, qx, qy, qz, qw)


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
    pose = _fixed_platform_pose_from_environment() if os.environ.get(FIXED_PLATFORM_ENV) == "1" else None
    launch(simulation_app, _profile(pose))
