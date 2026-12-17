"""Deterministic v3 collection plan and recoverable on-disk manifest."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time

from ..hover_control import (
    HOVER_ARM_COMMAND_SPEED_ENV,
    HOVER_ARM_PHYSICS_SPEED_ENV,
    HoverArmSpeedConfig,
)
from ..schema import (
    COLLECTION_MANIFEST_FILENAME,
    COLLECTION_MANIFEST_SCHEMA,
    COLLECTION_PROFILE,
    DEFAULT_DATASET_NAME,
    DATASET_CONTRACT,
    DATASET_FPS,
    ROBOT_TYPE,
    is_incompatible_dataset_name,
    lerobot_features,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
DATASET_NAME_PATTERN = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")
PLATFORM_X_OFFSET_MIN_M = -0.03
PLATFORM_X_OFFSET_MAX_M = 0.03
PLATFORM_Y_OFFSET_MIN_M = -0.05
PLATFORM_Y_OFFSET_MAX_M = 0.05
EXPECTED_SAMPLE_PERIOD_NS = 20_000_000
EPISODE_RESULT_SCHEMA = "rflyarm_hover_episode_result_v1"
# The intent lives beside the dataset root, not inside it.  This lets the
# writer create a fresh LeRobot root while preserving the immutable collection
# configuration across the narrow window between the first commit and the
# launcher's manifest update.
COLLECTION_MANIFEST_INTENT_SUFFIX = ".collection_manifest.intent.json"


def _name(value: str) -> str:
    candidate = str(value).strip()
    if not candidate or not DATASET_NAME_PATTERN.fullmatch(candidate):
        raise ValueError("dataset name must contain only letters, digits, dots, underscores, and dashes")
    if is_incompatible_dataset_name(candidate):
        raise ValueError(
            f"dataset name {candidate!r} is legacy, read-only, or reserved for a "
            f"different collection generation; use {DEFAULT_DATASET_NAME!r} or a "
            "distinct v3 pilot name"
        )
    return candidate


def _repo_id(dataset_name: str) -> str:
    return f"local/{_name(dataset_name)}"


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_worktree_dirty() -> bool | None:
    try:
        output = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(output.strip())


def _schedule_hash(schedule: list[tuple[float, float]]) -> str:
    payload = json.dumps(schedule, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_platform_offset_schedule(
    *, total_episodes: int, nominal_episodes: int, seed: int, randomize: bool
) -> list[tuple[float, float]]:
    """Build a deterministic nominal-then-stratified XY offset schedule."""

    total_episodes = int(total_episodes)
    nominal_episodes = int(nominal_episodes)
    if total_episodes <= 0:
        raise ValueError("total_episodes must be positive")
    if nominal_episodes < 0 or nominal_episodes > total_episodes:
        raise ValueError("nominal_episodes must be within [0, total_episodes]")
    if not randomize:
        return [(0.0, 0.0)] * total_episodes
    randomized_count = total_episodes - nominal_episodes
    if randomized_count == 0:
        return [(0.0, 0.0)] * total_episodes
    rng = random.Random(int(seed))
    x_strata = list(range(randomized_count))
    y_strata = list(range(randomized_count))
    rng.shuffle(x_strata)
    rng.shuffle(y_strata)
    schedule = [(0.0, 0.0)] * nominal_episodes
    for index in range(randomized_count):
        # A Latin-hypercube permutation covers both axes without clustering,
        # while jitter inside each stratum avoids a rigid grid.
        fraction_x = (x_strata[index] + rng.random()) / randomized_count
        fraction_y = (y_strata[index] + rng.random()) / randomized_count
        dx = PLATFORM_X_OFFSET_MIN_M + fraction_x * (PLATFORM_X_OFFSET_MAX_M - PLATFORM_X_OFFSET_MIN_M)
        dy = PLATFORM_Y_OFFSET_MIN_M + fraction_y * (PLATFORM_Y_OFFSET_MAX_M - PLATFORM_Y_OFFSET_MIN_M)
        schedule.append((dx, dy))
    return schedule


def _read_json_object(path: Path, *, label: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"unable to read {label}: {path}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"{label} must contain a JSON object: {path}")
    return payload


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _manifest_intent_path(root: Path) -> Path:
    """Return the pre-commit collection configuration lock path."""

    return root.parent / f".{root.name}{COLLECTION_MANIFEST_INTENT_SUFFIX}"


def _episode_result_path(root: Path, episode_index: int) -> Path:
    return root / "collection" / "episodes" / f"episode-{int(episode_index):06d}.json"


def _manifest_episode_entry(
    *, result: dict[str, object], schedule: list[tuple[float, float]], recovered: bool
) -> dict[str, object]:
    if result.get("schema") != EPISODE_RESULT_SCHEMA:
        raise RuntimeError("unexpected episode result schema")
    episode_index = int(result.get("episode_index", -1))
    if episode_index < 0 or episode_index >= len(schedule):
        raise RuntimeError(f"episode result index is outside the schedule: {episode_index}")
    dx, dy = schedule[episode_index]
    return {
        "episode_index": episode_index,
        "platform_offset_m": {"x": dx, "y": dy},
        "rotation_rad": result.get("rotation_rad"),
        "capture_boundary_simulation_time_ns": result.get("capture_boundary_simulation_time_ns"),
        "metrics": result.get("metrics"),
        "simulator_metrics": result.get("simulator_metrics"),
        "result_file": str(Path("collection") / "episodes" / f"episode-{episode_index:06d}.json"),
        "recovered_after_interruption": bool(recovered),
        "completed_at_unix_s": result.get("written_at_unix_s", time.time()),
    }


def _validate_manifest_configuration(
    *,
    manifest: dict[str, object],
    dataset_name: str,
    total_episodes: int,
    seed: int,
    nominal_episodes: int,
    randomize: bool,
    schedule: list[tuple[float, float]],
    speed_config: HoverArmSpeedConfig,
) -> None:
    """Validate immutable collection settings before resuming or recovering.

    The same check is used for the on-dataset manifest and the pre-commit
    intent lock.  Keeping it in one place prevents a retry from silently
    changing the speed or randomization schedule after an interruption.
    """

    if manifest.get("schema") != COLLECTION_MANIFEST_SCHEMA:
        raise RuntimeError("unexpected collection manifest schema")
    if manifest.get("collection_profile") != COLLECTION_PROFILE:
        raise RuntimeError("unexpected collection profile")
    if manifest.get("dataset_name") != dataset_name:
        raise RuntimeError("collection manifest dataset mismatch")
    control_profile = manifest.get("control_profile")
    try:
        command_speed = float(control_profile["arm_command_speed_rad_s"])
        physics_speed = float(control_profile["arm_physics_speed_rad_s"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise RuntimeError("collection manifest has invalid arm speed settings") from error
    if (
        command_speed != speed_config.command_speed_rad_s
        or physics_speed != speed_config.physics_speed_rad_s
    ):
        raise RuntimeError("hover arm speed arguments do not match the existing collection manifest")
    try:
        target_episodes = int(manifest["target_episodes"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise RuntimeError("collection manifest has an invalid target episode count") from error
    if target_episodes != int(total_episodes):
        raise RuntimeError(
            f"--episodes must match the existing collection manifest target ({target_episodes})"
        )
    randomization = manifest.get("randomization")
    if not isinstance(randomization, dict):
        raise RuntimeError("collection manifest has no randomization object")
    expected_hash = _schedule_hash(schedule)
    try:
        randomization_matches = (
            bool(randomization["enabled"]) == bool(randomize)
            and int(randomization["seed"]) == int(seed)
            and int(randomization["nominal_episodes"]) == int(nominal_episodes)
            and randomization["schedule_sha256"] == expected_hash
        )
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise RuntimeError("collection manifest has invalid randomization settings") from error
    if not randomization_matches:
        raise RuntimeError("collection randomization arguments do not match the existing manifest")


def _new_manifest(
    *,
    dataset_name: str,
    total_episodes: int,
    seed: int,
    nominal_episodes: int,
    randomize: bool,
    schedule: list[tuple[float, float]],
    speed_config: HoverArmSpeedConfig,
) -> dict[str, object]:
    return {
        "schema": COLLECTION_MANIFEST_SCHEMA,
        "collection_profile": COLLECTION_PROFILE,
        "dataset_name": dataset_name,
        "repo_id": _repo_id(dataset_name),
        "dataset_contract": DATASET_CONTRACT,
        "robot_type": ROBOT_TYPE,
        "target_episodes": int(total_episodes),
        "committed_episodes": 0,
        "fps": DATASET_FPS,
        "source_period_ns": EXPECTED_SAMPLE_PERIOD_NS,
        "strict_source_timestamps": True,
        "capture_handshake_schema": "rflyarm_il_capture_handshake_v1",
        "git_commit": _git_commit(),
        "git_worktree_dirty": _git_worktree_dirty(),
        "randomization": {
            "enabled": bool(randomize),
            "seed": int(seed),
            "nominal_episodes": int(nominal_episodes),
            "algorithm": "nominal_then_latin_hypercube_v1",
            "x_range_m": [PLATFORM_X_OFFSET_MIN_M, PLATFORM_X_OFFSET_MAX_M],
            "y_range_m": [PLATFORM_Y_OFFSET_MIN_M, PLATFORM_Y_OFFSET_MAX_M],
            "schedule_sha256": _schedule_hash(schedule),
            "schedule": [
                {"episode_index": index, "dx_m": dx, "dy_m": dy}
                for index, (dx, dy) in enumerate(schedule)
            ],
        },
        "control_profile": {
            "arm_command_speed_rad_s": speed_config.command_speed_rad_s,
            "arm_physics_speed_rad_s": speed_config.physics_speed_rad_s,
            "arm_command_step_rad_at_50_hz": speed_config.command_step_rad_at_50_hz,
            "environment": {
                HOVER_ARM_COMMAND_SPEED_ENV: format(speed_config.command_speed_rad_s, ".17g"),
                HOVER_ARM_PHYSICS_SPEED_ENV: format(speed_config.physics_speed_rad_s, ".17g"),
            },
        },
        "episodes": [],
        "created_at_unix_s": time.time(),
        "updated_at_unix_s": time.time(),
    }


def _open_manifest(
    *,
    root: Path,
    dataset_name: str,
    committed: int,
    total_episodes: int,
    seed: int,
    nominal_episodes: int,
    randomize: bool,
    schedule: list[tuple[float, float]],
    speed_config: HoverArmSpeedConfig,
) -> tuple[Path, dict[str, object]]:
    path = root / COLLECTION_MANIFEST_FILENAME
    if path.is_file():
        manifest = _read_json_object(path, label="collection manifest")
        try:
            _validate_manifest_configuration(
                manifest=manifest,
                dataset_name=dataset_name,
                total_episodes=total_episodes,
                seed=seed,
                nominal_episodes=nominal_episodes,
                randomize=randomize,
                schedule=schedule,
                speed_config=speed_config,
            )
        except RuntimeError as error:
            raise RuntimeError(f"{error}: {path}") from error
        episodes = manifest.get("episodes")
        if not isinstance(episodes, list) or len(episodes) > committed:
            entry_count = len(episodes) if isinstance(episodes, list) else "invalid"
            raise RuntimeError(
                f"collection manifest has {entry_count} "
                f"episode entries but LeRobot metadata reports {committed}"
            )
        for episode_index, entry in enumerate(episodes):
            if not isinstance(entry, dict) or int(entry.get("episode_index", -1)) != episode_index:
                raise RuntimeError(f"collection manifest episode {episode_index} has an invalid index")
        manifest_changed = False
        for episode_index in range(len(episodes), committed):
            result = _read_json_object(
                _episode_result_path(root, episode_index),
                label=f"episode {episode_index} result",
            )
            entry = _manifest_episode_entry(result=result, schedule=schedule, recovered=True)
            if int(entry["episode_index"]) != episode_index:
                raise RuntimeError(f"episode result index mismatch while recovering {episode_index}")
            episodes.append(entry)
            manifest_changed = True
        if int(manifest.get("committed_episodes", -1)) != len(episodes):
            manifest["committed_episodes"] = len(episodes)
            manifest_changed = True
        if manifest_changed:
            manifest["updated_at_unix_s"] = time.time()
            _write_json_atomic(path, manifest)
        return path, manifest
    intent_path = _manifest_intent_path(root)
    if intent_path.is_file():
        manifest = _read_json_object(intent_path, label="collection manifest intent")
        try:
            _validate_manifest_configuration(
                manifest=manifest,
                dataset_name=dataset_name,
                total_episodes=total_episodes,
                seed=seed,
                nominal_episodes=nominal_episodes,
                randomize=randomize,
                schedule=schedule,
                speed_config=speed_config,
            )
        except RuntimeError as error:
            raise RuntimeError(f"{error}: {intent_path}") from error
    else:
        manifest = _new_manifest(
            dataset_name=dataset_name,
            total_episodes=total_episodes,
            seed=seed,
            nominal_episodes=nominal_episodes,
            randomize=randomize,
            schedule=schedule,
            speed_config=speed_config,
        )
    episodes = manifest["episodes"]
    assert isinstance(episodes, list)
    for episode_index in range(committed):
        result = _read_json_object(
            _episode_result_path(root, episode_index),
            label=f"episode {episode_index} result",
        )
        entry = _manifest_episode_entry(result=result, schedule=schedule, recovered=True)
        if int(entry["episode_index"]) != episode_index:
            raise RuntimeError(f"episode result index mismatch while rebuilding {episode_index}")
        episodes.append(entry)
    if committed > 0:
        manifest["committed_episodes"] = committed
        manifest["updated_at_unix_s"] = time.time()
        _write_json_atomic(path, manifest)
    elif not intent_path.is_file():
        # Persist the immutable settings before the first writer/collector
        # process starts.  The intent remains beside the root as a recovery
        # lock; unlike the dataset manifest, it can exist before LeRobot has
        # created ``meta/info.json``.
        _write_json_atomic(intent_path, manifest)
    return path, manifest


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
            raise RuntimeError(f"dataset at {root} is missing feature {key!r}; refusing to append")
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
