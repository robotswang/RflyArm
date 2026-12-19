#!/usr/bin/env python3
"""Launch the Rflyarm simulation with an optional visualizer selection.

The default is the interactive Kit window; ``--viz none`` selects headless
offscreen rendering. Use ``--no-cameras`` to skip RGB-D sensors for lighter
interactive flight checks. Flight starts only after
a ROS 2 ``/task/command`` takeoff action; subsequent pose
commands are accepted on ``/drone/cmd_pose`` or ``/drone/cmd_vel``. Velocity
commands use prioritized map-frame linear and angular XYZ velocity, with a 0.5 s receipt
watchdog that brakes into position hold. The arm and gripper are driven
through ``/joint_command``. Independent gripper targets use
``/gripper/cmd_position``. Both interfaces normalize the gripper to ``[-1, 1]``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rflyarm.launch.bootstrap import ISAAC_MARKER, bootstrap_isaac
from rflyarm.launch.isaac import run_kit
from simulation.config import (
    DEVICE,
    LIDAR_KIT_ARGS,
    LIDAR_TIMING_KIT_ARGS,
    cameras_enabled,
    lidar_enabled,
    lidar_motion_bvh_enabled,
)


VIZ_ENV = "RFLYARM_VIZ"
VIZ_CHOICES = ("kit", "none")


def _resolve_visualizer() -> list[str]:
    """Honor the parent task's visualizer choice, defaulting to Kit."""

    requested = os.environ.get(VIZ_ENV, "kit")
    requested = requested.strip().lower()
    if requested not in VIZ_CHOICES:
        raise RuntimeError(f"invalid {VIZ_ENV}={requested!r}; expected one of {', '.join(VIZ_CHOICES)}")
    return [requested]


def _configure_visualizer_from_cli(argv: list[str]) -> str:
    """Configure public launch options before Isaac Lab bootstraps."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viz",
        choices=VIZ_CHOICES,
        default=_resolve_visualizer()[0],
    )
    parser.add_argument(
        "--no-cameras", action="store_true", help="Skip RGB-D sensors and camera rendering setup"
    )
    parser.add_argument("--no-lidar", action="store_true", help="Skip the flight-plate RTX lidar")
    parser.add_argument(
        "--no-ros",
        action="store_true",
        help="Skip the ROS 2 bridge and RTX lidar. The platform stays locked at its initial pose.",
    )
    args = parser.parse_args(argv)
    if args.no_ros:
        os.environ["RFLYARM_NO_ROS"] = "1"
    if args.no_cameras:
        os.environ["RFLYARM_ENABLE_CAMERAS"] = "0"
    if args.no_lidar or os.environ.get("RFLYARM_NO_ROS") == "1":
        os.environ["RFLYARM_ENABLE_LIDAR"] = "0"
    mode = str(args.viz)
    os.environ[VIZ_ENV] = mode
    return mode


def _run_runtime(simulation_app):
    from simulation.runtime import main as run_runtime

    run_runtime(simulation_app)


def main():
    if os.environ.get(ISAAC_MARKER) != "1":
        _configure_visualizer_from_cli(sys.argv[1:])
    bootstrap_isaac(__file__)
    args = []
    if lidar_enabled():
        args.append(LIDAR_TIMING_KIT_ARGS)
    if lidar_motion_bvh_enabled():
        args.append(LIDAR_KIT_ARGS)
    run_kit(
        _run_runtime,
        visualizer=_resolve_visualizer(),
        device=DEVICE,
        enable_cameras=cameras_enabled() or lidar_enabled(),
        kit_args=" ".join(args),
    )


if __name__ == "__main__":
    main()
