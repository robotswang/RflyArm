"""Manage the isolated LeRobot service and ROS client as independent processes."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import time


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


def deployment_environment(src: Path) -> dict[str, str]:
    """The ROS child sources Humble, while the model uses Conda Python."""
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    # Do not leak ROS Humble's Python 3.10 site-packages into the Conda
    # Python 3.12 server.  The ROS child sources Humble itself after launch.
    environment["PYTHONPATH"] = str(src)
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
    return environment


def run_deployment(
    *,
    server_command: list[str],
    ros_command: list[str],
    project_root: Path,
    socket_path: Path,
    timeout_s: float,
    environment: dict[str, str],
) -> int:
    server = None
    ros_client = None
    try:
        server = subprocess.Popen(
            server_command,
            cwd=project_root,
            env=environment,
            start_new_session=True,
        )
        wait_for_socket(socket_path, server, timeout_s)
        ros_client = subprocess.Popen(
            ros_command,
            cwd=project_root,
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
        try:
            terminate_process(ros_client)
        finally:
            terminate_process(server)
