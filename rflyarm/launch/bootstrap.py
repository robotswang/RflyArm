"""Run Isaac Lab and ROS 2 Humble with their own Python and shared libraries."""

import os
from pathlib import Path

from rflyarm.core.assets import REPO_ROOT

ISAAC_MARKER = "RFLYARM_ISAACLAB_BOOTSTRAPPED"
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
ROS_PYTHON = Path("/usr/bin/python3")


def isaac_paths():
    lab = Path(os.getenv("ISAACLAB_PATH", REPO_ROOT.parent / "IsaacLab")).expanduser().resolve()
    venv = lab / ".venv"
    default_sim = venv / "lib/python3.12/site-packages/isaacsim"
    sim = Path(os.getenv("ISAACSIM_PATH", default_sim)).expanduser().resolve()
    # Keep the venv symlink intact so Python finds pyvenv.cfg.
    return venv / "bin/python", sim


def _clean_environment():
    environment = os.environ.copy()
    for name in (
        "PYTHONPATH",
        "PYTHONHOME",
        "ROS_DISTRO",
        "AMENT_PREFIX_PATH",
        "COLCON_PREFIX_PATH",
        "RMW_IMPLEMENTATION",
        "LD_LIBRARY_PATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "ISAACSIM_PYTHON_EXE",
    ):
        environment.pop(name, None)
    return environment


def isaac_environment(*, ros=False):
    python, sim = isaac_paths()
    environment = _clean_environment()
    environment.update(
        ISAACLAB_PATH=str(python.parents[2]),
        ISAACSIM_PATH=str(sim),
        ISAACSIM_PYTHON_EXE=str(python),
        PYTHONNOUSERSITE="1",
    )
    if ros:
        # Load the cp312 bridge before importing rclpy. The host uses cp310.
        lib = sim / "exts/isaacsim.ros2.core/humble/lib"
        if not lib.is_dir():
            raise FileNotFoundError(f"Missing Isaac Sim ROS 2 Humble libraries: {lib}")
        environment.update(
            ROS_DISTRO="humble", RMW_IMPLEMENTATION="rmw_fastrtps_cpp", LD_LIBRARY_PATH=str(lib)
        )
    return environment


def bootstrap_isaac(script):
    if os.environ.get(ISAAC_MARKER) == "1":
        return
    python, _ = isaac_paths()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(f"Missing Isaac Lab Python: {python}. See README.md for uv sync.")
    environment = isaac_environment(ros=True)
    environment[ISAAC_MARKER] = "1"
    os.execve(python, [str(python), str(Path(script).resolve())], environment)


def bootstrap_ros(script, marker, args=()):
    if os.environ.get(marker) == "1":
        return
    if not ROS_SETUP.is_file():
        raise FileNotFoundError(f"Missing environment setup: {ROS_SETUP}")
    environment = _clean_environment()
    environment[marker] = "1"
    command = [
        "/usr/bin/bash",
        "-c",
        'set -e; source "$1"; shift; exec "$@"',
        Path(script).name,
        str(ROS_SETUP),
        str(ROS_PYTHON),
        str(Path(script).resolve()),
        *args,
    ]
    os.execve(command[0], command, environment)
