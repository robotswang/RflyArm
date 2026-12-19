#!/usr/bin/env python3
"""Start the airborne simulator with internal hover control and both RGB-D cameras."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rflyarm.launch.bootstrap import ISAAC_MARKER, bootstrap_isaac
from rflyarm.launch.isaac import run_kit
from simulation.config import DEVICE
from simulation.hover.control import (
    HOVER_ARM_COMMAND_SPEED_ENV,
    HOVER_ARM_PHYSICS_SPEED_ENV,
    HOVER_ARM_SPEED_CANDIDATES_RAD_S,
    INITIAL_AIRBORNE_POSE_ENV,
    initial_airborne_pose,
    read_airborne_pose,
    resolve_hover_arm_speed_config,
    validate_platform_offset,
)


VIZ_ENV = "RFLYARM_VIZ"
VIZ_CHOICES = ("kit", "none")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--viz", choices=VIZ_CHOICES, help="Kit window or headless rendering")
    parser.add_argument("--no-ros", action="store_true", help="Skip the ROS 2 bridge")
    parser.add_argument(
        "--arm-speed-rad-s", type=float, choices=HOVER_ARM_SPEED_CANDIDATES_RAD_S,
        help="Arm command speed limit in rad/s",
    )
    parser.add_argument(
        "--arm-physics-speed-rad-s", type=float,
        help="PhysX ceiling in rad/s (default 5 at full speed or 1.2 times a lower command limit)",
    )
    parser.add_argument("--platform-offset-m", type=float, nargs=2, metavar=("DX", "DY"))
    parser.add_argument("--platform-offset-x-m", type=float, help="Initial X offset in metres")
    parser.add_argument("--platform-offset-y-m", type=float, help="Initial Y offset in metres")
    return parser


def _configure_visualizer_from_cli(argv: list[str]) -> str:
    """Validate all options and pass them through the shared Isaac bootstrap."""
    parser = build_parser()
    args = parser.parse_args(argv)
    mode = args.viz or os.environ.get(VIZ_ENV, "kit").strip().lower()
    if mode not in VIZ_CHOICES:
        parser.error(f"invalid {VIZ_ENV}={mode!r}")

    dx, dy = args.platform_offset_x_m, args.platform_offset_y_m
    if args.platform_offset_m is not None:
        if dx is not None or dy is not None:
            parser.error("choose either --platform-offset-m or both split offset options")
        dx, dy = args.platform_offset_m
    try:
        speed = resolve_hover_arm_speed_config(
            command_speed_rad_s=args.arm_speed_rad_s,
            physics_speed_rad_s=args.arm_physics_speed_rad_s,
        )
        # A direct launch can provide a complete pose, including the initial yaw.
        if dx is not None or dy is not None or read_airborne_pose() is None:
            if dx is None and dy is None:
                dx = os.getenv("RFLYARM_PLATFORM_DX_M")
                dy = os.getenv("RFLYARM_PLATFORM_DY_M")
            dx, dy = validate_platform_offset(dx, dy)
            os.environ["RFLYARM_PLATFORM_DX_M"] = format(dx, ".17g")
            os.environ["RFLYARM_PLATFORM_DY_M"] = format(dy, ".17g")
            os.environ[INITIAL_AIRBORNE_POSE_ENV] = initial_airborne_pose(dx, dy)
    except ValueError as error:
        parser.error(str(error))

    os.environ[VIZ_ENV] = mode
    os.environ[HOVER_ARM_COMMAND_SPEED_ENV] = format(speed.command_speed_rad_s, ".17g")
    os.environ[HOVER_ARM_PHYSICS_SPEED_ENV] = format(speed.physics_speed_rad_s, ".17g")
    if args.no_ros:
        os.environ["RFLYARM_NO_ROS"] = "1"
    return mode


def _run_runtime(simulation_app):
    from simulation.hover.runtime import main as run_hover

    run_hover(simulation_app)


def main(argv: list[str] | None = None) -> None:
    if os.environ.get(ISAAC_MARKER) != "1":
        _configure_visualizer_from_cli(sys.argv[1:] if argv is None else argv)
    bootstrap_isaac(__file__)
    run_kit(_run_runtime, visualizer=[os.environ.get(VIZ_ENV, "kit")], device=DEVICE, enable_cameras=True)


if __name__ == "__main__":
    main()
