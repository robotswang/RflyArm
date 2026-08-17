#!/usr/bin/env python3
"""Record measured-state position-generalized bulb-removal demonstrations.

This launcher starts the measured ROS 2 recorder and the fixed
``run_fixed_remove_once.py`` entrypoint.  ``--episodes`` controls the target
dataset size and ``--viz`` selects Kit or the headless camera-rendering mode;
both options are consumed by this launcher and the visualizer choice is
forwarded only to the simulator child.  Every collection episode samples a
deterministic, continuous platform XY offset; position generalization is part
of the collection contract and cannot be disabled.  Resume bookkeeping comes
from the LeRobot dataset's ``meta/info.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import signal
import stat
import subprocess
import time
from pathlib import Path


DATASET_FPS = 50
# The dataset name derives the LeRobot root, the repo id, and the writer socket
# together, so a named collection can never mix another dataset's resume
# bookkeeping with its own frames.
DEFAULT_DATASET_NAME = "rflyarm_bulb_remove_once"
DATASET_NAME_PATTERN = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")
DATASET_NAME_MAX_LENGTH = 64
SIM_PYTHON = Path("/usr/bin/python3")
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
VIZ_ENV = "RFLYARM_IL_VIZ"
COMPLETION_MARKER_ENV = "RFLYARM_IL_COMPLETION_MARKER"
PLATFORM_DX_ENV = "RFLYARM_IL_PLATFORM_DX_M"
PLATFORM_DY_ENV = "RFLYARM_IL_PLATFORM_DY_M"
VIZ_CHOICES = ("kit", "none")
# All public entrypoints default to the interactive Kit window.  Pass
# ``--viz none`` explicitly for offscreen collection.
DEFAULT_VIZ = "kit"
# The safe workspace was checked over the complete compensated TCP path.  Keep
# this sequence deterministic so resuming a dataset or retrying a failed
# episode selects exactly the same platform pose for a global episode index.
PLATFORM_SEQUENCE_SEED = 0
PLATFORM_DX_MIN_M = -0.005
PLATFORM_DX_MAX_M = +0.005
PLATFORM_DY_MIN_M = -0.010
PLATFORM_DY_MAX_M = 0.0


def _root() -> Path:
    """Return the ``bulb_removal_il`` package root."""

    return Path(__file__).resolve().parents[1]


def _validate_dataset_name(name: str) -> str:
    """Return a dataset name safe to use as a path and LeRobot repo segment.

    The name becomes a directory, a socket filename, and the second half of a
    ``local/<name>`` repo id, so reject anything that could escape the data
    directory or split the repo id.
    """

    candidate = str(name).strip()
    if not candidate:
        raise ValueError("dataset name must not be empty")
    if len(candidate) > DATASET_NAME_MAX_LENGTH:
        raise ValueError(
            f"dataset name must be at most {DATASET_NAME_MAX_LENGTH} characters, "
            f"got {len(candidate)}"
        )
    if not DATASET_NAME_PATTERN.fullmatch(candidate):
        raise ValueError(
            "dataset name must start with a letter or digit and contain only "
            f"letters, digits, dots, underscores, and dashes, got {name!r}"
        )
    return candidate


def _socket_for(dataset_name: str) -> Path:
    """Return the writer socket dedicated to one dataset name."""

    name = _validate_dataset_name(dataset_name)
    return _root() / "cache" / f"lerobot_writer_{name}.sock"


def _dataset_root_for(dataset_name: str) -> Path:
    return _root() / "data" / "lerobot" / _validate_dataset_name(dataset_name)


def _repo_id_for(dataset_name: str) -> str:
    return f"local/{_validate_dataset_name(dataset_name)}"


def _default_socket() -> Path:
    """Use the default remove-once writer socket."""

    return _socket_for(DEFAULT_DATASET_NAME)


def _default_dataset_root() -> Path:
    return _dataset_root_for(DEFAULT_DATASET_NAME)


def _default_repo_id() -> str:
    return _repo_id_for(DEFAULT_DATASET_NAME)


def _platform_offset_for_episode(episode_index: int) -> tuple[float, float]:
    """Return the reproducible continuous XY offset for one global episode.

    A fresh deterministic generator per index makes a failed episode retry
    stable and avoids coupling future samples to process lifetime or resume
    boundaries.  The string seed is versioned so changing the sequence later
    must be an explicit dataset-contract change.
    """

    index = int(episode_index)
    if index < 0:
        raise ValueError("episode_index must be non-negative")
    generator = random.Random(
        f"rflyarm-il-platform-v1:{PLATFORM_SEQUENCE_SEED}:{index}"
    )
    return (
        generator.uniform(PLATFORM_DX_MIN_M, PLATFORM_DX_MAX_M),
        generator.uniform(PLATFORM_DY_MIN_M, PLATFORM_DY_MAX_M),
    )


def _base_child_environment(environment: dict[str, str]) -> dict[str, str]:
    """Return a clean shared environment for writer and recorder children."""

    clean = environment.copy()
    # These are private per-episode controls.  Never let stale caller values
    # leak into the writer or recorder; only the simulator receives a fresh,
    # fully validated set from _build_simulation_environment.
    for internal_name in (
        PLATFORM_DX_ENV,
        PLATFORM_DY_ENV,
        COMPLETION_MARKER_ENV,
        VIZ_ENV,
    ):
        clean.pop(internal_name, None)
    return clean


def _committed_episode_count(dataset_root: Path) -> int:
    """Read the committed episode count from LeRobot's metadata.

    The finalized LeRobot dataset already records the authoritative episode
    count in ``meta/info.json``.
    """

    if not dataset_root.exists():
        return 0

    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        raise RuntimeError(f"dataset root exists but meta/info.json is missing: {info_path}")
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        total_episodes = int(info.get("total_episodes", -1))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"could not read dataset metadata: {info_path}") from error
    if total_episodes < 0:
        raise RuntimeError(f"dataset metadata has an invalid total_episodes value: {info_path}")
    return total_episodes


def _wait_for_socket(path: Path, timeout_s: float) -> None:
    """Wait until the writer has created a Unix-domain socket."""

    deadline = time.monotonic() + float(timeout_s)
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


def _terminate(
    proc: subprocess.Popen[object] | None,
    *,
    name: str,
    timeout_s: float = 60.0,
) -> None:
    """Interrupt a child process group and escalate if it does not exit."""

    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGINT)
        else:
            proc.send_signal(signal.SIGINT)
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait(timeout=10.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Record measured-state bulb-removal demonstrations with mandatory "
            "platform-position generalization."
        )
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="number of successful episodes to collect (default: 10)",
    )
    parser.add_argument(
        "--viz",
        choices=VIZ_CHOICES,
        default=DEFAULT_VIZ,
        help=(
            "visualizer used by the fixed simulator: 'none' disables the "
            "window while retaining camera rendering (default: kit)"
        ),
    )
    parser.add_argument(
        "--dataset-name",
        default=DEFAULT_DATASET_NAME,
        help=(
            "dataset name; selects the LeRobot root "
            "bulb_removal_il/data/lerobot/<name>, the repo id local/<name>, "
            f"and a dedicated writer socket (default: {DEFAULT_DATASET_NAME})"
        ),
    )
    return parser


def _build_writer_command(
    *, resume: bool = False, dataset_name: str = DEFAULT_DATASET_NAME
) -> list[str]:
    """Build the writer command for one named dataset."""

    script = _root() / "src" / "bulb_removal_il" / "dataset" / "writer.py"
    command = [
        "conda",
        "run",
        "-n",
        "lerobot",
        "python",
        str(script),
        "--socket",
        str(_socket_for(dataset_name)),
        "--root",
        str(_dataset_root_for(dataset_name)),
        "--repo-id",
        _repo_id_for(dataset_name),
        "--fps",
        str(DATASET_FPS),
    ]
    if resume:
        command.append("--resume")
    return command


def _build_collector_command(
    *,
    completion_marker: Path,
    episodes: int = 1,
    dataset_name: str = DEFAULT_DATASET_NAME,
) -> list[str]:
    """Build the measured-state ROS recorder command."""

    script = _root() / "scripts" / "record_dataset_node.py"
    shell_command = " ".join(
        [
            f"source {shlex.quote(str(ROS_SETUP))}",
            "&&",
            "exec",
            shlex.quote(str(SIM_PYTHON)),
            shlex.quote(str(script)),
            "--episodes",
            str(int(episodes)),
            "--socket",
            shlex.quote(str(_socket_for(dataset_name))),
            "--timeout-s",
            "600",
            "--completion-marker",
            shlex.quote(str(completion_marker)),
        ]
    )
    return ["/usr/bin/bash", "-lc", shell_command]


def _validate_viz(viz: str) -> str:
    """Validate and normalize a visualizer mode used by child processes."""

    normalized = str(viz).strip().lower()
    if normalized not in VIZ_CHOICES:
        raise ValueError(
            f"invalid viz mode {viz!r}; expected one of {', '.join(VIZ_CHOICES)}"
        )
    return normalized


def _build_simulation_command(*, viz: str | None = None) -> list[str]:
    """Build the fixed-remove-once command.

    The fixed entrypoint remains argument-free when called without a mode,
    preserving its public zero-argument contract.  The dataset launcher passes
    an explicit ``--viz`` mode so that the simulator can select Kit or a
    headless camera-rendering experience without changing completion logic.
    """

    command = [str(SIM_PYTHON), str(_root() / "scripts" / "run_fixed_remove_once.py")]
    if viz is not None:
        command.extend(["--viz", _validate_viz(viz)])
    return command


def _build_simulation_environment(
    env: dict[str, str],
    *,
    viz: str = DEFAULT_VIZ,
    completion_marker: Path | None = None,
    platform_offset_xy_m: tuple[float, float],
) -> dict[str, str]:
    """Return a private environment for the simulator child.

    The writer and ROS recorder keep the caller's environment unchanged.  The
    visualizer choice is scoped to the simulator process, where it survives
    the ROS/Isaac Lab re-exec chain.
    """

    normalized = _validate_viz(viz)
    simulation_env = env.copy()
    simulation_env[VIZ_ENV] = normalized
    dx_m, dy_m = (float(value) for value in platform_offset_xy_m)
    if not math.isfinite(dx_m) or not PLATFORM_DX_MIN_M <= dx_m <= PLATFORM_DX_MAX_M:
        raise ValueError(
            f"platform dx must be in [{PLATFORM_DX_MIN_M}, {PLATFORM_DX_MAX_M}] m"
        )
    if not math.isfinite(dy_m) or not PLATFORM_DY_MIN_M <= dy_m <= PLATFORM_DY_MAX_M:
        raise ValueError(
            f"platform dy must be in [{PLATFORM_DY_MIN_M}, {PLATFORM_DY_MAX_M}] m"
        )
    simulation_env[PLATFORM_DX_ENV] = format(dx_m, ".17g")
    simulation_env[PLATFORM_DY_ENV] = format(dy_m, ".17g")
    if completion_marker is not None:
        simulation_env[COMPLETION_MARKER_ENV] = str(completion_marker)
    else:
        simulation_env.pop(COMPLETION_MARKER_ENV, None)
    return simulation_env


def _spawn_episode_processes(
    *,
    resume: bool,
    env: dict[str, str],
    completion_marker: Path,
    platform_offset_xy_m: tuple[float, float],
    viz: str = DEFAULT_VIZ,
    dataset_name: str = DEFAULT_DATASET_NAME,
) -> tuple[subprocess.Popen[object], subprocess.Popen[object], subprocess.Popen[object]]:
    """Start writer, recorder, and the fixed one-stroke simulation."""

    writer = subprocess.Popen(
        _build_writer_command(resume=resume, dataset_name=dataset_name),
        env=env,
        start_new_session=True,
    )
    collector = None
    try:
        _wait_for_socket(_socket_for(dataset_name), timeout_s=120.0)
        collector = subprocess.Popen(
            _build_collector_command(
                completion_marker=completion_marker,
                episodes=1,
                dataset_name=dataset_name,
            ),
            env=env,
            start_new_session=True,
        )
        simulator = subprocess.Popen(
            _build_simulation_command(viz=viz),
            env=_build_simulation_environment(
                env,
                viz=viz,
                completion_marker=completion_marker,
                platform_offset_xy_m=platform_offset_xy_m,
            ),
            start_new_session=True,
        )
    except Exception:
        _terminate(collector, name="collector")
        _terminate(writer, name="writer")
        raise
    return writer, collector, simulator


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    try:
        dataset_name = _validate_dataset_name(args.dataset_name)
    except ValueError as error:
        parser.error(str(error))

    socket_path = _socket_for(dataset_name)
    if socket_path.exists():
        if not socket_path.is_socket():
            raise RuntimeError(f"refusing to remove non-socket writer path: {socket_path}")
        socket_path.unlink()

    dataset_root = _dataset_root_for(dataset_name)
    committed_episodes = _committed_episode_count(dataset_root)
    episodes_to_collect = int(args.episodes) - committed_episodes
    if episodes_to_collect <= 0:
        print(
            f"[IL] dataset {dataset_name} already has {committed_episodes} "
            f"committed episodes; target={args.episodes}; nothing to collect",
            flush=True,
        )
        return 0

    print(
        f"[IL] dataset {dataset_name} target={args.episodes} "
        f"committed={committed_episodes}; "
        f"collecting {episodes_to_collect} new successful episodes",
        flush=True,
    )
    print(f"[IL] root={dataset_root} repo_id={_repo_id_for(dataset_name)}", flush=True)

    env = _base_child_environment(dict(os.environ))
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HOME"] = str(_root() / "cache" / "huggingface")
    env["HF_DATASETS_CACHE"] = str(_root() / "cache" / "huggingface" / "datasets")
    env["HF_HUB_CACHE"] = str(_root() / "cache" / "huggingface" / "hub")

    for index in range(episodes_to_collect):
        writer = None
        collector = None
        simulator = None
        completion_marker = (
            _root()
            / "cache"
            / f"fixed_remove_once_completion_{os.getpid()}_{time.time_ns()}_{index}.json"
        )
        episode_index = committed_episodes + index
        platform_offset_xy_m = _platform_offset_for_episode(episode_index)
        print(
            f"[IL] episode {episode_index}: mandatory platform offset "
            f"dx={platform_offset_xy_m[0] * 1000.0:+.3f} mm "
            f"dy={platform_offset_xy_m[1] * 1000.0:+.3f} mm",
            flush=True,
        )
        try:
            writer, collector, simulator = _spawn_episode_processes(
                resume=dataset_root.exists() or committed_episodes > 0 or index > 0,
                env=env,
                completion_marker=completion_marker,
                platform_offset_xy_m=platform_offset_xy_m,
                viz=args.viz,
                dataset_name=dataset_name,
            )
            collector_rc = collector.wait()
            if collector_rc != 0:
                return int(collector_rc)
            try:
                writer_rc = writer.wait(timeout=60.0)
            except subprocess.TimeoutExpired:
                _terminate(writer, name="writer")
                raise TimeoutError("writer did not finalize after collector completed")
            if writer_rc != 0:
                return int(writer_rc)
            try:
                simulator_rc = simulator.wait(timeout=120.0)
            except subprocess.TimeoutExpired:
                _terminate(simulator, name="simulator")
                raise TimeoutError("fixed demonstration did not shut down")
            if simulator_rc != 0:
                return int(simulator_rc)
            print(
                f"[IL] {dataset_name} committed "
                f"{committed_episodes + index + 1}/{args.episodes} episodes",
                flush=True,
            )
        except KeyboardInterrupt:
            return 130
        finally:
            # The fixed demonstration normally shuts down Isaac Sim itself;
            # these calls also cover recorder/writer failures and Ctrl-C.
            _terminate(simulator, name="simulator")
            _terminate(collector, name="collector")
            _terminate(writer, name="writer")
            try:
                completion_marker.unlink()
            except FileNotFoundError:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
