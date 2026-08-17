#!/usr/bin/env python3
"""Launch the Rflyarm simulation with an optional visualizer selection.

The default is the interactive Kit window; ``--viz none`` selects headless
offscreen rendering while keeping cameras enabled.  Flight starts only after
a ROS 2 ``/task/command`` takeoff action; subsequent pose
commands are accepted on ``/drone/cmd_pose``.  The arm and gripper are driven
through ``/joint_command``; the ``gripper`` position in that JointState is
normalized to ``[-1, 1]`` (the internal actuator remains in radians).
"""

from __future__ import annotations

import argparse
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
VIZ_ENV = "RFLYARM_IL_VIZ"
VIZ_CHOICES = ("kit", "none")


def _resolve_visualizer() -> list[str]:
    """Resolve the requested visualizer.

    An inherited value is intentional: the fixed IL client chooses its mode
    before launching this zero-argument simulator child.  With no inherited
    selection, ordinary launches continue to default to Kit.
    """

    requested = os.environ.get(VIZ_ENV, "kit")
    requested = requested.strip().lower()
    if requested not in VIZ_CHOICES:
        raise RuntimeError(
            f"invalid {VIZ_ENV}={requested!r}; expected one of {', '.join(VIZ_CHOICES)}"
        )
    return [requested]


def _configure_visualizer_from_cli(argv: list[str]) -> str:
    """Accept only the public visualizer option before Isaac Lab bootstraps."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viz",
        choices=VIZ_CHOICES,
        default=_resolve_visualizer()[0],
    )
    mode = str(parser.parse_args(argv).viz)
    os.environ[VIZ_ENV] = mode
    return mode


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


if __name__ == "__main__" and os.environ.get(BOOTSTRAP_MARKER) != "1":
    _configure_visualizer_from_cli(sys.argv[1:])
_bootstrap_isaaclab()

from isaaclab.app import AppLauncher


# Dataset collection opts into Isaac Lab's offscreen visualizer through
# ``RFLYARM_IL_VIZ=none``. Cameras remain enabled, so both RGB streams are
# still rendered. Every normal zero-argument launch keeps the Kit window.
visualizer = _resolve_visualizer()
app_launcher = AppLauncher(
    {
        "visualizer": visualizer,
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
