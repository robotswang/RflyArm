#!/usr/bin/env python3
"""Collect successful free-hover demonstrations with the hover one-stroke script."""

from __future__ import annotations

import argparse
import errno
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bulb_removal_hover_il.dataset.collection import (
    EPISODE_RESULT_SCHEMA as EPISODE_RESULT_SCHEMA,
    PLATFORM_X_OFFSET_MIN_M as PLATFORM_X_OFFSET_MIN_M,
    PLATFORM_X_OFFSET_MAX_M as PLATFORM_X_OFFSET_MAX_M,
    PLATFORM_Y_OFFSET_MIN_M as PLATFORM_Y_OFFSET_MIN_M,
    PLATFORM_Y_OFFSET_MAX_M as PLATFORM_Y_OFFSET_MAX_M,
    _committed,
    _episode_result_path,
    _manifest_episode_entry,
    _name,
    _open_manifest,
    _read_json_object,
    _repo_id,
    _write_json_atomic,
    build_platform_offset_schedule,
)
from bulb_removal_hover_il.schema import DATASET_FPS, DEFAULT_DATASET_NAME
from bulb_removal_hover_il.hover_control import (
    HOVER_ARM_SPEED_CANDIDATES_RAD_S,
    export_hover_arm_speed_config,
    resolve_hover_arm_speed_config,
)

VIZ_CHOICES = ("kit", "none")
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
SYSTEM_PYTHON = Path("/usr/bin/python3")
PLATFORM_DX_ENV = "RFLYARM_IL_PLATFORM_DX_M"
PLATFORM_DY_ENV = "RFLYARM_IL_PLATFORM_DY_M"
CAPTURE_HANDSHAKE_ENV = "RFLYARM_IL_CAPTURE_HANDSHAKE"
DEFAULT_NOMINAL_EPISODES = 10
DEFAULT_RANDOM_SEED = 20260827


def _root() -> Path:
    return ROOT


def _dataset_root(dataset_name: str) -> Path:
    return _root() / "data" / "lerobot" / _name(dataset_name)


def _socket(dataset_name: str) -> Path:
    return _root() / "cache" / f"lerobot_writer_{_name(dataset_name)}.sock"


def prepare_writer_socket_path(path: Path) -> None:
    """Remove a stale writer endpoint, refusing to disturb an active writer.

    ``bind_unix`` performs the same check in the writer process, but the
    launcher must not unlink the endpoint before that process starts: doing so
    would allow two launchers to bind independent writers to the same dataset.
    """

    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(mode):
        raise RuntimeError(f"writer endpoint is not a socket: {path}")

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
            raise RuntimeError(
                f"cannot verify writer socket ownership: {path}: {error}"
            ) from error
    else:
        raise RuntimeError(f"an active hover writer already owns socket: {path}")
    finally:
        probe.close()


def _wait_socket(path: Path, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            time.sleep(0.1)
            continue
        if stat.S_ISSOCK(mode):
            return
        time.sleep(0.1)
    raise TimeoutError(f"writer socket did not appear: {path}")


def _terminate(process: subprocess.Popen | None, name: str) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=60.0)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def _writer_command(dataset_name: str, *, resume: bool) -> list[str]:
    script = _root() / "src" / "bulb_removal_hover_il" / "dataset" / "writer.py"
    command = [
        "conda",
        "run",
        "-n",
        "lerobot",
        "python",
        str(script),
        "--socket",
        str(_socket(dataset_name)),
        "--root",
        str(_dataset_root(dataset_name)),
        "--repo-id",
        _repo_id(dataset_name),
        "--fps",
        str(DATASET_FPS),
    ]
    if resume:
        command.append("--resume")
    return command


def _collector_command(
    dataset_name: str,
    completion_marker: Path,
    capture_handshake: Path,
    episode_result: Path,
    hover_position: tuple[float, float, float],
) -> list[str]:
    script = _root() / "scripts" / "record_hover_dataset_node.py"
    x, y, z = hover_position
    shell = " ".join(
        [
            f"source {ROS_SETUP}",
            "&&",
            "exec",
            str(SYSTEM_PYTHON),
            str(script),
            "--episodes",
            "1",
            "--socket",
            str(_socket(dataset_name)),
            "--completion-marker",
            str(completion_marker),
            "--capture-handshake",
            str(capture_handshake),
            "--episode-result",
            str(episode_result),
            "--timeout-s",
            "600",
            "--hover-position",
            f"{x:.9f}",
            f"{y:.9f}",
            f"{z:.9f}",
        ]
    )
    return ["/usr/bin/bash", "-lc", shell]


def _simulation_command(viz: str) -> list[str]:
    script = _root() / "scripts" / "run_hover_remove_once.py"
    return [str(SYSTEM_PYTHON), str(script), "--viz", viz]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--viz", choices=VIZ_CHOICES, default="none")
    parser.add_argument("--hover-position", type=float, nargs=3, default=(0.06, -0.2, 7.701665))
    parser.add_argument(
        "--arm-speed-rad-s",
        type=float,
        choices=HOVER_ARM_SPEED_CANDIDATES_RAD_S,
        default=None,
        help="hover-only command speed; approved pilot candidates are 0.5 and 0.3",
    )
    parser.add_argument(
        "--arm-physics-speed-rad-s",
        type=float,
        default=None,
        help="optional PhysX joint-speed ceiling (default: 1.2x command speed)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--nominal-episodes",
        type=int,
        default=DEFAULT_NOMINAL_EPISODES,
        help="number of leading zero-offset episodes",
    )
    parser.add_argument(
        "--no-randomize",
        action="store_true",
        help="disable XY initial-pose randomization (recommended for pilot datasets)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    if args.nominal_episodes < 0:
        parser.error("nominal-episodes must be non-negative")
    randomize = not args.no_randomize
    nominal_episodes = (
        args.episodes
        if not randomize
        else min(int(args.nominal_episodes), int(args.episodes))
    )
    try:
        dataset_name = _name(args.dataset_name)
        speed_config = resolve_hover_arm_speed_config(
            command_speed_rad_s=args.arm_speed_rad_s,
            physics_speed_rad_s=args.arm_physics_speed_rad_s,
        )
    except ValueError as error:
        parser.error(str(error))

    environment = os.environ.copy()
    export_hover_arm_speed_config(speed_config, environment)

    root = _dataset_root(dataset_name)
    committed = _committed(root)
    schedule = build_platform_offset_schedule(
        total_episodes=args.episodes,
        nominal_episodes=nominal_episodes,
        seed=args.seed,
        randomize=randomize,
    )
    manifest_path, manifest = _open_manifest(
        root=root,
        dataset_name=dataset_name,
        committed=committed,
        total_episodes=args.episodes,
        seed=args.seed,
        nominal_episodes=nominal_episodes,
        randomize=randomize,
        schedule=schedule,
        speed_config=speed_config,
    )
    # Recover/update the manifest before checking whether collection is already
    # complete.  Otherwise an interruption after the final LeRobot commit but
    # before the launcher's manifest write leaves a permanently incomplete
    # dataset that every retry incorrectly treats as finished.
    remaining = args.episodes - committed
    if remaining <= 0:
        print(f"[IL] {dataset_name} already has {committed} episodes", flush=True)
        return 0
    socket_path = _socket(dataset_name)
    prepare_writer_socket_path(socket_path)

    environment["PYTHONUNBUFFERED"] = "1"
    environment["HF_HOME"] = str(_root() / "cache" / "huggingface")
    environment["HF_DATASETS_CACHE"] = str(_root() / "cache" / "huggingface" / "datasets")
    environment["HF_HUB_CACHE"] = str(_root() / "cache" / "huggingface" / "hub")

    for offset in range(remaining):
        episode_index = committed + offset
        token = f"{os.getpid()}_{time.time_ns()}"
        completion_marker = _root() / "cache" / f"hover_completion_{token}.json"
        capture_handshake = _root() / "cache" / f"hover_capture_{token}.json"
        episode_result = _episode_result_path(root, episode_index)
        dx, dy = schedule[episode_index]
        writer = collector = simulator = None
        try:
            writer = subprocess.Popen(
                _writer_command(dataset_name, resume=(root.exists() or episode_index > 0)),
                env=environment,
                start_new_session=True,
            )
            _wait_socket(socket_path)
            collector = subprocess.Popen(
                _collector_command(
                    dataset_name,
                    completion_marker,
                    capture_handshake,
                    episode_result,
                    tuple(args.hover_position),
                ),
                cwd=_root().parents[0],
                env=environment,
                start_new_session=True,
            )
            simulation_env = environment.copy()
            simulation_env["RFLYARM_IL_COMPLETION_MARKER"] = str(completion_marker)
            simulation_env[CAPTURE_HANDSHAKE_ENV] = str(capture_handshake)
            simulation_env[PLATFORM_DX_ENV] = f"{dx:.9f}"
            simulation_env[PLATFORM_DY_ENV] = f"{dy:.9f}"
            simulator = subprocess.Popen(
                _simulation_command(args.viz),
                cwd=_root().parents[0],
                env=simulation_env,
                start_new_session=True,
            )
            collector_rc = collector.wait()
            if collector_rc != 0:
                return int(collector_rc)
            writer_rc = writer.wait(timeout=120.0)
            if writer_rc != 0:
                return int(writer_rc)
            simulator_rc = simulator.wait(timeout=120.0)
            if simulator_rc != 0:
                return int(simulator_rc)
            result = _read_json_object(episode_result, label="episode result")
            entry = _manifest_episode_entry(
                result=result, schedule=schedule, recovered=False
            )
            if int(entry.get("episode_index", -1)) != episode_index:
                raise RuntimeError(
                    f"episode result index={result.get('episode_index')!r}, "
                    f"expected {episode_index}"
                )
            episodes = manifest.get("episodes")
            if not isinstance(episodes, list):
                raise RuntimeError("collection manifest episode list became invalid")
            episodes.append(entry)
            manifest["committed_episodes"] = len(episodes)
            manifest["updated_at_unix_s"] = time.time()
            _write_json_atomic(manifest_path, manifest)
            print(f"[IL] committed {episode_index + 1}/{args.episodes}", flush=True)
        finally:
            _terminate(simulator, "simulator")
            _terminate(collector, "collector")
            _terminate(writer, "writer")
            for path in (completion_marker, capture_handshake):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
