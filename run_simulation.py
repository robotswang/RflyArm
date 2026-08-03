#!/usr/bin/env python3
"""Launch the flight Rflyarm simulation with its fixed interactive setup.

This public entrypoint intentionally accepts no command-line arguments.  Flight
starts only after a ROS 2 ``/task/command`` takeoff action; subsequent pose
commands are accepted on ``/drone/cmd_pose``.  The arm and gripper are driven
through ``/joint_command``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

from simulation.config import DEVICE


PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_DIR.parent
ISAACLAB_DIR = Path(
    os.environ.get("ISAACLAB_PATH", str(WORKSPACE_DIR / "IsaacLab"))
).expanduser().resolve()
ISAACSIM_DIR = Path(
    os.environ.get("ISAACSIM_PATH", str(WORKSPACE_DIR / "isaacsim"))
).expanduser().resolve()
ISAACLAB_LAUNCHER = ISAACLAB_DIR / "isaaclab.sh"
ISAACSIM_ROS_SETUP = ISAACSIM_DIR / "setup_ros_env.sh"
BOOTSTRAP_MARKER = "RFLYARM_ISAACLAB_BOOTSTRAPPED"


def _reject_command_line_arguments() -> None:
    """Keep the public launcher contract independent of command-line flags."""

    if len(sys.argv) == 1:
        return
    arguments = " ".join(sys.argv[1:])
    raise SystemExit(
        "run_simulation.py does not accept parameters; use exactly "
        f"'./run_simulation.py' (received: {arguments})"
    )


def _bootstrap_isaaclab() -> None:
    """Re-exec this file through Isaac Lab with Isaac Sim ROS libraries."""

    if os.environ.get(BOOTSTRAP_MARKER) == "1":
        return
    if not ISAACLAB_LAUNCHER.is_file() or not os.access(ISAACLAB_LAUNCHER, os.X_OK):
        raise FileNotFoundError(f"Isaac Lab launcher not found: {ISAACLAB_LAUNCHER}")
    if not ISAACSIM_ROS_SETUP.is_file():
        raise FileNotFoundError(
            f"Isaac Sim ROS environment not found: {ISAACSIM_ROS_SETUP}"
        )

    environment = os.environ.copy()
    for name in (
        "PYTHONPATH",
        "ROS_DISTRO",
        "AMENT_PREFIX_PATH",
        "COLCON_PREFIX_PATH",
        "RMW_IMPLEMENTATION",
        "LD_LIBRARY_PATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
    ):
        environment.pop(name, None)
    environment[BOOTSTRAP_MARKER] = "1"

    # setup_ros_env.sh must be sourced because it exports the ROS library
    # paths needed by Isaac Sim's Python process.  No script arguments are
    # forwarded: AppLauncher is configured directly below.
    command = [
        "/usr/bin/bash",
        "-c",
        'set -e; source "$1"; shift; exec "$@"',
        "run_simulation.py",
        str(ISAACSIM_ROS_SETUP),
        str(ISAACLAB_LAUNCHER),
        "-p",
        str(Path(__file__).resolve()),
    ]
    os.execve(command[0], command, environment)


_reject_command_line_arguments()
_bootstrap_isaaclab()

from isaaclab.app import AppLauncher


# The simulation always starts with an Isaac Sim GUI and camera rendering.
# This is a fixed application configuration, not a user-selectable CLI mode.
app_launcher = AppLauncher(
    {
        "visualizer": ["kit"],
        "visualizer_explicit": True,
        "enable_cameras": True,
        "device": DEVICE,
    }
)
simulation_app = app_launcher.app


def _run_runtime() -> None:
    """Import Isaac/PXR-dependent runtime code only after Kit has started."""

    from simulation.runtime import main as run_runtime

    run_runtime(simulation_app)


if __name__ == "__main__":
    try:
        _run_runtime()
    except Exception as exc:
        print(f"[Rflyarm] fatal error: {exc}", file=sys.stderr)
        raise
    finally:
        simulation_app.close()
