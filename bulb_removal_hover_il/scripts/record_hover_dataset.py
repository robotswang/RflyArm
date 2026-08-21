#!/usr/bin/env python3
"""Collect successful free-hover demonstrations with the hover one-stroke script."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bulb_removal_hover_il.schema import (
    DEFAULT_DATASET_NAME,
    DATASET_CONTRACT,
    DATASET_FPS,
    ROBOT_TYPE,
    is_incompatible_dataset_name,
    lerobot_features,
)

DATASET_NAME_PATTERN = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")
VIZ_CHOICES = ("kit", "none")
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
SYSTEM_PYTHON = Path("/usr/bin/python3")


def _root() -> Path:
    return ROOT


def _name(value: str) -> str:
    candidate = str(value).strip()
    if not candidate or not DATASET_NAME_PATTERN.fullmatch(candidate):
        raise ValueError("dataset name must contain only letters, digits, dots, underscores, and dashes")
    if is_incompatible_dataset_name(candidate):
        raise ValueError(
            f"dataset name {candidate!r} belongs to a legacy/deprecated hover contract; "
            "use the v2 dataset name"
        )
    return candidate


def _dataset_root(dataset_name: str) -> Path:
    return _root() / "data" / "lerobot" / _name(dataset_name)


def _socket(dataset_name: str) -> Path:
    return _root() / "cache" / f"lerobot_writer_{_name(dataset_name)}.sock"


def _repo_id(dataset_name: str) -> str:
    return f"local/{_name(dataset_name)}"


def _committed(root: Path) -> int:
    if not root.exists():
        return 0
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise RuntimeError(f"dataset root exists without metadata: {info_path}")
    payload = json.loads(info_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"dataset metadata must be an object: {info_path}")
    if payload.get("robot_type") != ROBOT_TYPE:
        raise RuntimeError(
            f"dataset at {root} has robot_type={payload.get('robot_type')!r}, "
            f"expected {ROBOT_TYPE!r}; refusing to append"
        )
    if int(payload.get("fps", -1)) != DATASET_FPS:
        raise RuntimeError(
            f"dataset at {root} has fps={payload.get('fps')!r}, "
            f"expected {DATASET_FPS}; refusing to append"
        )
    features = payload.get("features")
    if not isinstance(features, dict):
        raise RuntimeError(f"dataset at {root} has no feature map; refusing to append")
    expected_features = lerobot_features()
    for key, expected in expected_features.items():
        actual = features.get(key)
        if not isinstance(actual, dict):
            raise RuntimeError(
                f"dataset at {root} is missing feature {key!r}; refusing to append"
            )
        try:
            actual_shape = tuple(int(value) for value in actual.get("shape", ()))
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"dataset at {root} has invalid shape for {key!r}; refusing to append"
            ) from error
        expected_shape = tuple(expected["shape"])
        if actual_shape != expected_shape or actual.get("names") != expected.get("names"):
            raise RuntimeError(
                f"dataset at {root} is not {DATASET_CONTRACT}: feature {key!r} "
                f"has shape/names={actual_shape}/{actual.get('names')!r}, "
                f"expected {expected_shape}/{expected.get('names')!r}; refusing to append"
            )
    episodes = int(payload.get("total_episodes", 0))
    if episodes < 0:
        raise RuntimeError(f"dataset at {root} has negative total_episodes={episodes}")
    return episodes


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
    marker: Path,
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
            str(marker),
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    try:
        dataset_name = _name(args.dataset_name)
    except ValueError as error:
        parser.error(str(error))

    root = _dataset_root(dataset_name)
    committed = _committed(root)
    remaining = args.episodes - committed
    if remaining <= 0:
        print(f"[IL] {dataset_name} already has {committed} episodes", flush=True)
        return 0

    socket_path = _socket(dataset_name)
    if socket_path.exists():
        if not socket_path.is_socket():
            raise RuntimeError(f"writer endpoint is not a socket: {socket_path}")
        socket_path.unlink()

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["HF_HOME"] = str(_root() / "cache" / "huggingface")
    environment["HF_DATASETS_CACHE"] = str(_root() / "cache" / "huggingface" / "datasets")
    environment["HF_HUB_CACHE"] = str(_root() / "cache" / "huggingface" / "hub")

    for offset in range(remaining):
        episode_index = committed + offset
        marker = _root() / "cache" / f"hover_completion_{os.getpid()}_{time.time_ns()}.json"
        writer = collector = simulator = None
        try:
            writer = subprocess.Popen(
                _writer_command(dataset_name, resume=(root.exists() or episode_index > 0)),
                env=environment,
                start_new_session=True,
            )
            _wait_socket(socket_path)
            collector = subprocess.Popen(
                _collector_command(dataset_name, marker, tuple(args.hover_position)),
                cwd=_root().parents[0],
                env=environment,
                start_new_session=True,
            )
            simulation_env = environment.copy()
            simulation_env["RFLYARM_IL_COMPLETION_MARKER"] = str(marker)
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
            print(f"[IL] committed {episode_index + 1}/{args.episodes}", flush=True)
        finally:
            _terminate(simulator, "simulator")
            _terminate(collector, "collector")
            _terminate(writer, "writer")
            try:
                marker.unlink()
            except FileNotFoundError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
