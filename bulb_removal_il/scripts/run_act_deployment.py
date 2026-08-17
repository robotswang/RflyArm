#!/usr/bin/env python3
"""Run the ACT server and preflight-checked ROS control node in one terminal.

Start ``./remove_bulb.py --fixed`` in terminal 1.  This launcher is terminal 2:
it starts the Python 3.12 ACT service through Conda, waits for its Unix socket,
then starts the Python 3.10 ROS Humble client.  Checks pass before control starts.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
ROS_PYTHON = Path("/usr/bin/python3")
# Resolved from PATH so the launcher does not depend on one user's home
# directory; ``record_fixed_dataset.py`` locates Conda the same way.
CONDA_EXE = shutil.which("conda")


def default_socket() -> Path:
    return ROOT / "cache" / "act_deployment.sock"


def prepare_socket_path(path: Path) -> None:
    """Remove only a stale Unix socket; never detach an active service."""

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
        raise RuntimeError(f"an active ACT service already owns deployment socket: {path}")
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
        "bulb_removal_il.inference.server",
        "--checkpoint",
        str(args.checkpoint),
        "--socket",
        str(args.socket),
        "--device",
        args.device,
        "--execute-steps",
        str(args.execute_steps),
    ]


def resolve_execute_steps(checkpoint: Path) -> int:
    """Read ``n_action_steps`` from a checkpoint's policy config."""

    config_path = Path(checkpoint).expanduser() / "pretrained_model" / "config.json"
    if not config_path.is_file():
        config_path = Path(checkpoint).expanduser() / "config.json"
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    steps = config.get("n_action_steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError(f"{config_path} has no usable n_action_steps: {steps!r}")
    return steps


def build_ros_command(args: argparse.Namespace) -> list[str]:
    command = [
        str(ROS_PYTHON),
        str(ROOT / "scripts" / "act_control_node.py"),
        "--socket",
        str(args.socket),
        "--fps",
        str(args.fps),
        "--episode-seconds",
        str(args.episode_seconds),
        "--stop-after-rotation-deg",
        str(args.stop_after_rotation_deg),
        "--inference-timeout-s",
        str(args.inference_timeout_s),
        "--observation-timeout-s",
        str(args.observation_timeout_s),
        "--max-joint-step-rad",
        str(args.max_joint_step_rad),
        "--log-every",
        str(args.log_every),
    ]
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
            raise RuntimeError(f"ACT server exited before becoming ready: return_code={return_code}")
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            time.sleep(0.1)
            continue
        if stat.S_ISSOCK(mode):
            return
        raise RuntimeError(f"ACT endpoint exists but is not a socket: {path}")
    raise TimeoutError(f"timed out waiting for ACT socket: {path}")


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
    # Default to the checkpoint's own n_action_steps.  A smaller value truncates
    # every predicted chunk, which can strand the policy in a dwell whose
    # "move on" intent lives in the discarded tail.
    parser.add_argument("--execute-steps", type=int, default=None)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--episode-seconds", type=float, default=20.0)
    parser.add_argument("--stop-after-rotation-deg", type=float, default=30.0)
    parser.add_argument("--inference-timeout-s", type=float, default=10.0)
    parser.add_argument("--observation-timeout-s", type=float, default=30.0)
    parser.add_argument("--startup-timeout-s", type=float, default=120.0)
    parser.add_argument("--max-joint-step-rad", type=float, default=0.02)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--server-start-timeout-s", type=float, default=120.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not ROS_SETUP.is_file() or not ROS_PYTHON.is_file():
        raise FileNotFoundError("ROS 2 Humble system runtime is unavailable")
    if CONDA_EXE is None:
        raise FileNotFoundError("Conda executable is unavailable on PATH")
    socket_path = args.socket.expanduser()
    prepare_socket_path(socket_path)
    args.socket = socket_path
    if args.execute_steps is None:
        args.execute_steps = resolve_execute_steps(args.checkpoint)
        print(
            f"[LAUNCH] execute-steps={args.execute_steps} "
            "(from the checkpoint's n_action_steps)",
            flush=True,
        )
    if args.execute_steps < 1:
        raise ValueError("--execute-steps must be at least 1")

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    # Do not leak ROS Humble's Python 3.10 site-packages into the Conda
    # Python 3.12 server.  The ROS child sources Humble itself after launch.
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
        "[DEPLOY] automatic preflight then control; "
        "start ./remove_bulb.py --fixed separately",
        flush=True,
    )

    server = None
    ros_client = None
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
                raise RuntimeError(f"ACT server exited unexpectedly: return_code={server_return}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        return 130
    finally:
        terminate_process(ros_client)
        terminate_process(server)


if __name__ == "__main__":
    raise SystemExit(main())
