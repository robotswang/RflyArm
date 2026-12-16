"""Start each runtime with its own Python and shared-library paths."""

from pathlib import Path
import os

from rflyarm.core.assets import REPO_ROOT

ISAAC_MARKER = "RFLYARM_ISAACLAB_BOOTSTRAPPED"
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
ROS_PYTHON = Path("/usr/bin/python3")


def isaac_paths():
    workspace = REPO_ROOT.parent
    lab = Path(os.getenv("ISAACLAB_PATH", workspace / "IsaacLab")).expanduser().resolve()
    sim = Path(os.getenv("ISAACSIM_PATH", workspace / "isaacsim")).expanduser().resolve()
    return lab / "isaaclab.sh", sim / "setup_ros_env.sh"


def _reexec(script, marker, setup, executable, args):
    if os.environ.get(marker) == "1":
        return
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise FileNotFoundError(f"Missing executable: {executable}")
    if not setup.is_file():
        raise FileNotFoundError(f"Missing environment setup: {setup}")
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
    environment[marker] = "1"
    command = [
        "/usr/bin/bash",
        "-c",
        'set -e; source "$1"; shift; exec "$@"',
        Path(script).name,
        str(setup),
        str(executable),
        *args,
    ]
    os.execve(command[0], command, environment)


def bootstrap_isaac(script):
    launcher, setup = isaac_paths()
    _reexec(script, ISAAC_MARKER, setup, launcher, ["-p", str(Path(script).resolve())])


def bootstrap_ros(script, marker, args=()):
    _reexec(script, marker, ROS_SETUP, ROS_PYTHON, [str(Path(script).resolve()), *args])
