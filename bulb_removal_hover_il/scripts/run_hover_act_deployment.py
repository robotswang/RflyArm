#!/usr/bin/env python3
"""Launch the hover ACT service and ROS 2 control node in terminal 2.

Terminal 1 must already be running ``run_hover_only.py``.  The ACT service is
started in the ``lerobot`` environment, while the ROS node runs with the
system Humble Python, matching the fixed-platform deployment architecture.
"""

from __future__ import annotations

import argparse
import errno
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
ROS_PYTHON = Path("/usr/bin/python3")
CONDA_EXE = shutil.which("conda")


def default_socket() -> Path:
    return ROOT / "cache" / "hover_act_v2_deployment.sock"


def prepare_socket_path(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    mode = path.lstat().st_mode
    if not stat.S_ISSOCK(mode):
        raise RuntimeError(f"refusing to remove non-socket deployment endpoint: {path}")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.2)
        probe.connect(str(path))
    except (ConnectionRefusedError, FileNotFoundError):
        path.unlink(missing_ok=True)
    except OSError as error:
        if error.errno in (errno.ECONNREFUSED, errno.ENOENT):
            path.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"cannot verify deployment socket ownership: {path}: {error}") from error
    else:
        raise RuntimeError(f"an active hover ACT service already owns deployment socket: {path}")
    finally:
        probe.close()


def build_server_command(args: argparse.Namespace) -> list[str]:
    return [
        str(CONDA_EXE),
        "run",
        "-s",
        "-n",
        args.conda_env,
        "python",
        "-m",
        "bulb_removal_hover_il.inference.server",
        "--checkpoint",
        str(args.checkpoint),
        "--socket",
        str(args.socket),
        "--device",
        args.device,
        "--execute-steps",
        str(args.execute_steps),
    ]


def build_ros_command(args: argparse.Namespace) -> list[str]:
    command = [
        str(ROS_PYTHON),
        str(ROOT / "scripts" / "run_hover_act_node.py"),
        "--socket",
        str(args.socket),
        "--fps",
        str(args.fps),
        "--episode-seconds",
        str(args.episode_seconds),
        "--inference-timeout-s",
        str(args.inference_timeout_s),
        "--observation-timeout-s",
        str(args.observation_timeout_s),
        "--max-joint-step-rad",
        str(args.max_joint_step_rad),
        "--hover-stable-duration-s",
        str(args.hover_stable_duration_s),
        "--log-every",
        str(args.log_every),
    ]
    if args.hover_position is not None:
        command.extend(["--hover-position", *(str(value) for value in args.hover_position)])
    shell_command = " && ".join(
        (
            f"source {shlex.quote(str(ROS_SETUP))}",
            f"exec {shlex.join(command)}",
        )
    )
    return ["/usr/bin/bash", "-lc", shell_command]


def wait_for_socket(path: Path, process: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(f"hover ACT server exited before ready: return_code={return_code}")
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            time.sleep(0.1)
            continue
        if stat.S_ISSOCK(mode):
            return
        raise RuntimeError(f"hover ACT endpoint exists but is not a socket: {path}")
    raise TimeoutError(f"timed out waiting for hover ACT socket: {path}")


def terminate_process(process: subprocess.Popen | None, *, timeout_s: float = 10.0) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5.0)
    except ProcessLookupError:
        return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--socket", type=Path, default=default_socket())
    parser.add_argument("--conda-env", default="lerobot")
    parser.add_argument("--device", default="cuda")
    # The checkpoint predicts 100 steps, but deployment deliberately executes
    # a shorter receding-horizon prefix so fresh state and image feedback can
    # correct phase errors before the next chunk is consumed.
    parser.add_argument("--execute-steps", type=int, default=20)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--episode-seconds", type=float, default=50.0)
    parser.add_argument("--inference-timeout-s", type=float, default=10.0)
    parser.add_argument("--observation-timeout-s", type=float, default=30.0)
    parser.add_argument("--startup-timeout-s", type=float, default=120.0)
    parser.add_argument("--max-joint-step-rad", type=float, default=0.02)
    parser.add_argument("--hover-stable-duration-s", type=float, default=0.20)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--hover-position", type=float, nargs=3, default=(0.06, -0.2, 7.701665))
    parser.add_argument("--server-start-timeout-s", type=float, default=120.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not ROS_SETUP.is_file() or not ROS_PYTHON.is_file():
        raise FileNotFoundError("ROS 2 Humble system runtime is unavailable")
    if CONDA_EXE is None:
        raise FileNotFoundError("Conda executable is unavailable on PATH")
    if (
        args.fps <= 0
        or args.episode_seconds <= 0
        or args.max_joint_step_rad <= 0
        or args.hover_stable_duration_s < 0
    ):
        raise ValueError(
            "fps, episode-seconds, and max-joint-step-rad must be positive; "
            "hover-stable-duration-s must be non-negative"
        )
    if args.execute_steps < 1:
        raise ValueError("--execute-steps must be at least 1")
    socket_path = args.socket.expanduser()
    prepare_socket_path(socket_path)
    args.socket = socket_path
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONPATH"] = str(ROOT / "src")
    for name in (
        "ROS_DISTRO",
        "AMENT_PREFIX_PATH",
        "COLCON_PREFIX_PATH",
        "RMW_IMPLEMENTATION",
        "LD_LIBRARY_PATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
    ):
        environment.pop(name, None)
    print(
        "[DEPLOY] hover ACT automatic preflight; start run_hover_only.py separately",
        flush=True,
    )
    server = ros_client = None
    try:
        server = subprocess.Popen(
            build_server_command(args),
            cwd=REPO_ROOT,
            env=environment,
            start_new_session=True,
        )
        wait_for_socket(socket_path, server, args.server_start_timeout_s)
        ros_client = subprocess.Popen(
            build_ros_command(args),
            cwd=REPO_ROOT,
            env=environment,
            start_new_session=True,
        )
        while True:
            ros_return = ros_client.poll()
            server_return = server.poll()
            if ros_return is not None:
                return int(ros_return)
            if server_return is not None:
                raise RuntimeError(f"hover ACT server exited unexpectedly: return_code={server_return}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        return 130
    finally:
        terminate_process(ros_client)
        terminate_process(server)


if __name__ == "__main__":
    raise SystemExit(main())
