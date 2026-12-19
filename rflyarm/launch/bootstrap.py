"""Select the native Isaac Lab and ROS 2 runtime for each platform."""

import os
import signal
import subprocess
import sys
from pathlib import Path

from rflyarm.core.assets import REPO_ROOT

WINDOWS = sys.platform == "win32"
ISAAC_MARKER = "RFLYARM_ISAACLAB_BOOTSTRAPPED"
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
ROS_PYTHON = Path("/usr/bin/python3")


def isaac_paths():
    lab = Path(os.getenv("ISAACLAB_PATH", REPO_ROOT.parent / "IsaacLab")).expanduser().resolve()
    venv = lab / ".venv"
    if WINDOWS:
        python = venv / "Scripts/python.exe"
        default_sim = venv / "Lib/site-packages/isaacsim"
    else:
        python = venv / "bin/python"
        default_sim = venv / "lib/python3.12/site-packages/isaacsim"
    sim = Path(os.getenv("ISAACSIM_PATH", default_sim)).expanduser().resolve()
    # Keep the venv symlink intact so Python finds pyvenv.cfg.
    return python, sim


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
    if WINDOWS:
        environment["PYTHONUTF8"] = "1"
        if ros:
            prefix = sim / "exts/isaacsim.ros2.core/jazzy"
            lib = prefix / "lib"
            for path in (lib / "rcl.dll", lib / "rmw_fastrtps_cpp.dll", prefix / "rclpy/rclpy"):
                if not path.exists():
                    raise FileNotFoundError(f"Missing Isaac Sim ROS 2 Jazzy component: {path}")
            environment.update(
                ROS_DISTRO="jazzy",
                RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
                AMENT_PREFIX_PATH=str(prefix),
                PATH=os.pathsep.join([str(lib), environment.get("PATH", "")]),
            )
    elif ros:
        # Load the cp312 bridge before importing rclpy. The host uses cp310.
        lib = sim / "exts/isaacsim.ros2.core/humble/lib"
        if not lib.is_dir():
            raise FileNotFoundError(f"Missing Isaac Sim ROS 2 Humble libraries: {lib}")
        environment.update(
            ROS_DISTRO="humble", RMW_IMPLEMENTATION="rmw_fastrtps_cpp", LD_LIBRARY_PATH=str(lib)
        )
    return environment


def launch_process(argv, environment):
    """Keep Windows launchers alive until their child shuts down."""
    if not WINDOWS:
        os.execve(argv[0], argv, environment)
        return
    # CTRL_BREAK is delivered to the whole simulator process group. Its
    # parent must wait for Kit to clean up before reporting an exit code.
    previous = signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    try:
        return subprocess.call(argv, env=environment)
    finally:
        signal.signal(signal.SIGBREAK, previous)


def _load_windows_ros():
    from simulation.ros.bootstrap import ensure_isaac_ros_python_path

    ensure_isaac_ros_python_path()


def bootstrap_isaac(script):
    ros = os.environ.get("RFLYARM_NO_ROS") != "1"
    if os.environ.get(ISAAC_MARKER) == "1":
        if WINDOWS and ros:
            _load_windows_ros()
        return
    python, _ = isaac_paths()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(f"Missing Isaac Lab Python: {python}. See README.md for uv sync.")
    environment = isaac_environment(ros=ros)
    environment[ISAAC_MARKER] = "1"
    argv = [str(python), str(Path(script).resolve())]
    if WINDOWS:
        raise SystemExit(launch_process(argv, environment))
    os.execve(python, argv, environment)


def bootstrap_ros(script, marker, args=()):
    if os.environ.get(marker) == "1":
        if WINDOWS:
            _load_windows_ros()
        return
    if WINDOWS:
        environment = isaac_environment(ros=True)
        environment[marker] = "1"
        argv = [str(isaac_paths()[0]), str(Path(script).resolve()), *args]
        raise SystemExit(launch_process(argv, environment))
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
