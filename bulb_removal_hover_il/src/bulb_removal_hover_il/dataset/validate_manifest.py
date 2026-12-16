"""Validate v3 collection provenance against independently measured statistics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from ..schema import (
    COLLECTION_MANIFEST_SCHEMA,
    COLLECTION_PROFILE,
    DATASET_CONTRACT,
    DATASET_FPS,
    ROBOT_TYPE,
    SUCCESS_ROTATION_RAD,
)


def validate_manifest_payload(
    payload: Mapping[str, Any],
    *,
    dataset_name: str,
    total_episodes: int,
    episode_lengths: Sequence[int],
    computed_episode_metrics: Sequence[Mapping[str, float | int]] | None = None,
    dataset_root: str | Path | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate the v3 collection sidecar while tolerating additive fields."""

    errors: list[str] = []
    manifest_physics_speed_rad_s: float | None = None
    expected_values = {
        "schema": COLLECTION_MANIFEST_SCHEMA,
        "collection_profile": COLLECTION_PROFILE,
        "dataset_name": dataset_name,
        "repo_id": f"local/{dataset_name}",
        "dataset_contract": DATASET_CONTRACT,
        "robot_type": ROBOT_TYPE,
        "fps": DATASET_FPS,
        "target_episodes": total_episodes,
        "committed_episodes": total_episodes,
        "source_period_ns": int(round(1.0e9 / DATASET_FPS)),
        "strict_source_timestamps": True,
        "capture_handshake_schema": "rflyarm_il_capture_handshake_v1",
    }
    for key, expected in expected_values.items():
        if payload.get(key) != expected:
            errors.append(f"collection manifest {key} is {payload.get(key)!r}, expected {expected!r}")
    for timestamp_key in ("created_at_unix_s", "updated_at_unix_s"):
        try:
            timestamp_value = float(payload.get(timestamp_key))
        except (TypeError, ValueError, OverflowError):
            errors.append(f"collection manifest {timestamp_key} is invalid")
            continue
        if not math.isfinite(timestamp_value) or timestamp_value <= 0.0:
            errors.append(f"collection manifest {timestamp_key} must be positive")
    git_commit = payload.get("git_commit")
    if not isinstance(git_commit, str) or not re.fullmatch(r"[0-9a-fA-F]{40,64}", git_commit):
        errors.append("collection manifest git_commit must be a full hexadecimal commit id")

    randomization = payload.get("randomization")
    schedule: Any = None
    if not isinstance(randomization, Mapping):
        errors.append("collection manifest randomization must be an object")
    else:
        if not isinstance(randomization.get("enabled"), bool):
            errors.append("collection manifest randomization.enabled must be boolean")
        if randomization.get("algorithm") != "nominal_then_latin_hypercube_v1":
            errors.append(
                "collection manifest randomization.algorithm is not 'nominal_then_latin_hypercube_v1'"
            )
        try:
            nominal_episodes = int(randomization.get("nominal_episodes"))
            int(randomization.get("seed"))
        except (TypeError, ValueError, OverflowError):
            errors.append("collection manifest randomization seed/count must be integers")
        else:
            if nominal_episodes < 0 or nominal_episodes > total_episodes:
                errors.append("collection manifest nominal_episodes is outside the dataset range")
        schedule_hash = randomization.get("schedule_sha256")
        if not isinstance(schedule_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", schedule_hash):
            errors.append("collection manifest randomization schedule_sha256 is invalid")
        schedule = randomization.get("schedule")
        if not isinstance(schedule, list):
            errors.append("collection manifest randomization.schedule must be a list")
        else:
            if len(schedule) != total_episodes:
                errors.append(
                    f"collection manifest schedule has {len(schedule)} entries, "
                    f"expected {total_episodes}"
                )
            schedule_offsets: list[tuple[float, float]] = []
            for schedule_index, item in enumerate(schedule):
                if not isinstance(item, Mapping):
                    errors.append(
                        f"collection manifest schedule entry {schedule_index} is not an object"
                    )
                    continue
                try:
                    item_episode_index = int(item.get("episode_index"))
                    offset_x = float(item.get("dx_m"))
                    offset_y = float(item.get("dy_m"))
                except (TypeError, ValueError, OverflowError):
                    errors.append(f"collection manifest schedule entry {schedule_index} is invalid")
                    continue
                if item_episode_index != schedule_index:
                    errors.append(
                        f"collection manifest schedule entry {schedule_index} has "
                        f"episode_index={item_episode_index}"
                    )
                if not (
                    math.isfinite(offset_x)
                    and math.isfinite(offset_y)
                    and -0.005 <= offset_x <= 0.005
                    and -0.010 <= offset_y <= 0.0
                ):
                    errors.append(
                        f"collection manifest schedule entry {schedule_index} "
                        "is outside approved XY ranges"
                    )
                schedule_offsets.append((offset_x, offset_y))
            if len(schedule_offsets) == total_episodes:
                expected_hash_payload = json.dumps(
                    schedule_offsets,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
                recomputed_hash = hashlib.sha256(expected_hash_payload).hexdigest()
                if isinstance(schedule_hash, str) and recomputed_hash != schedule_hash:
                    errors.append("collection manifest schedule_sha256 does not match schedule entries")
                try:
                    nominal_count = int(randomization.get("nominal_episodes", -1))
                except (TypeError, ValueError, OverflowError):
                    nominal_count = -1
                randomization_enabled = bool(randomization.get("enabled"))
                for schedule_index, (offset_x, offset_y) in enumerate(schedule_offsets):
                    if not randomization_enabled:
                        if offset_x != 0.0 or offset_y != 0.0:
                            errors.append(
                                "collection manifest non-randomized schedule entries "
                                "must have zero offsets"
                            )
                    elif schedule_index < nominal_count and (offset_x != 0.0 or offset_y != 0.0):
                        errors.append(
                            "collection manifest nominal schedule entries must have zero offsets"
                        )
                    elif schedule_index >= nominal_count and (offset_x == 0.0 and offset_y == 0.0):
                        errors.append(
                            "collection manifest randomized schedule entries must have non-zero offsets"
                        )
            else:
                schedule_offsets = []
        for key, expected_range in (
            ("x_range_m", [-0.005, 0.005]),
            ("y_range_m", [-0.010, 0.0]),
        ):
            try:
                actual_range = [float(value) for value in randomization.get(key, ())]
            except (TypeError, ValueError, OverflowError):
                actual_range = []
            if actual_range != expected_range:
                errors.append(
                    f"collection manifest randomization {key} is {actual_range!r}, "
                    f"expected {expected_range!r}"
                )

    control_profile = payload.get("control_profile")
    environment = control_profile.get("environment") if isinstance(control_profile, Mapping) else None
    if not isinstance(environment, Mapping):
        errors.append("collection manifest control_profile.environment must be an object")
    else:
        command_key = "RFLYARM_HOVER_ARM_MAX_SPEED_RAD_S"
        physics_key = "RFLYARM_HOVER_ARM_PHYSICS_MAX_SPEED_RAD_S"
        try:
            command_speed = float(environment.get(command_key))
            physics_speed = float(environment.get(physics_key))
        except (TypeError, ValueError, OverflowError):
            errors.append("collection manifest does not record both resolved hover arm speed limits")
        else:
            if command_speed not in (0.3, 0.5):
                errors.append(
                    f"collection manifest command speed is {command_speed}, expected 0.3 or 0.5 rad/s"
                )
            if not math.isfinite(physics_speed) or physics_speed <= command_speed:
                errors.append(
                    "collection manifest physical joint speed ceiling must be finite and "
                    "greater than the command speed"
                )
            else:
                manifest_physics_speed_rad_s = physics_speed
            direct_control_values = {
                "arm_command_speed_rad_s": command_speed,
                "arm_physics_speed_rad_s": physics_speed,
                "arm_command_step_rad_at_50_hz": command_speed / DATASET_FPS,
            }
            for key, expected_value in direct_control_values.items():
                try:
                    actual_value = float(control_profile.get(key))
                except (TypeError, ValueError, OverflowError):
                    errors.append(f"collection manifest control_profile.{key} is invalid")
                    continue
                if not math.isclose(actual_value, expected_value, rel_tol=0.0, abs_tol=1.0e-12):
                    errors.append(
                        f"collection manifest control_profile.{key} is {actual_value}, "
                        f"expected {expected_value}"
                    )
    episodes = payload.get("episodes")
    if not isinstance(episodes, list):
        errors.append("collection manifest episodes must be a list")
        episodes = []
    if len(episodes) != total_episodes:
        errors.append(f"collection manifest has {len(episodes)} episodes, dataset has {total_episodes}")
    observed_indices: list[int] = []
    for list_index, episode in enumerate(episodes):
        if not isinstance(episode, Mapping):
            errors.append(f"collection manifest episode {list_index} is not an object")
            continue
        try:
            episode_index = int(episode.get("episode_index"))
        except (TypeError, ValueError, OverflowError):
            errors.append(f"collection manifest episode {list_index} has invalid episode_index")
            continue
        observed_indices.append(episode_index)
        try:
            rotation_rad = float(episode.get("rotation_rad"))
        except (TypeError, ValueError, OverflowError):
            errors.append(f"collection manifest episode {episode_index} has invalid rotation_rad")
        else:
            if not math.isfinite(rotation_rad) or rotation_rad < SUCCESS_ROTATION_RAD:
                errors.append(
                    f"collection manifest episode {episode_index} rotation is "
                    f"{rotation_rad:.9g} rad, below {SUCCESS_ROTATION_RAD:.9g} rad"
                )
        platform_offset = episode.get("platform_offset_m")
        if not isinstance(platform_offset, Mapping):
            errors.append(f"collection manifest episode {episode_index} has no platform_offset_m object")
        else:
            try:
                offset_x = float(platform_offset.get("x"))
                offset_y = float(platform_offset.get("y"))
            except (TypeError, ValueError, OverflowError):
                errors.append(f"collection manifest episode {episode_index} has invalid platform offset")
            else:
                if not (-0.005 <= offset_x <= 0.005 and -0.010 <= offset_y <= 0.0):
                    errors.append(
                        f"collection manifest episode {episode_index} platform offset "
                        "is outside the approved XY ranges"
                    )
                if isinstance(schedule, list) and 0 <= episode_index < len(schedule):
                    schedule_item = schedule[episode_index]
                    if isinstance(schedule_item, Mapping):
                        try:
                            schedule_x = float(schedule_item.get("dx_m"))
                            schedule_y = float(schedule_item.get("dy_m"))
                        except (TypeError, ValueError, OverflowError):
                            pass
                        else:
                            if not math.isclose(
                                offset_x, schedule_x, rel_tol=0.0, abs_tol=1.0e-12
                            ) or not math.isclose(offset_y, schedule_y, rel_tol=0.0, abs_tol=1.0e-12):
                                errors.append(
                                    f"collection manifest episode {episode_index} platform offset "
                                    "does not match randomization schedule"
                                )
        result_file = episode.get("result_file")
        expected_result_file = f"collection/episodes/episode-{episode_index:06d}.json"
        if result_file != expected_result_file:
            errors.append(
                f"collection manifest episode {episode_index} result_file is "
                f"{result_file!r}, expected {expected_result_file!r}"
            )
        elif dataset_root is not None and not (Path(dataset_root) / result_file).is_file():
            errors.append(
                f"collection manifest episode {episode_index} result file is missing: "
                f"{Path(dataset_root) / result_file}"
            )
        if not isinstance(episode.get("recovered_after_interruption"), bool):
            errors.append(
                f"collection manifest episode {episode_index} "
                "recovered_after_interruption must be boolean"
            )
        try:
            completed_at_unix_s = float(episode.get("completed_at_unix_s"))
        except (TypeError, ValueError, OverflowError):
            errors.append(f"collection manifest episode {episode_index} has invalid completion time")
        else:
            if not math.isfinite(completed_at_unix_s) or completed_at_unix_s <= 0.0:
                errors.append(
                    f"collection manifest episode {episode_index} completion time must be positive"
                )
        simulator_metrics = episode.get("simulator_metrics")
        if not isinstance(simulator_metrics, Mapping):
            errors.append(f"collection manifest episode {episode_index} has no simulator_metrics object")
        else:
            for simulator_metric_name in (
                "maximum_platform_position_error_m",
                "maximum_platform_linear_speed_m_s",
                "maximum_platform_angular_speed_rad_s",
                "maximum_position_deviation_m",
            ):
                try:
                    simulator_metric = float(simulator_metrics.get(simulator_metric_name))
                except (TypeError, ValueError, OverflowError):
                    errors.append(
                        f"collection manifest episode {episode_index} has invalid "
                        f"simulator metric {simulator_metric_name}"
                    )
                    continue
                if not math.isfinite(simulator_metric) or simulator_metric < 0.0:
                    errors.append(
                        f"collection manifest episode {episode_index} simulator metric "
                        f"{simulator_metric_name} must be finite and non-negative"
                    )
        metrics = episode.get("metrics")
        if not isinstance(metrics, Mapping):
            errors.append(f"collection manifest episode {episode_index} has no metrics object")
            continue
        if 0 <= episode_index < len(episode_lengths):
            try:
                manifest_frames = int(metrics.get("frames"))
            except (TypeError, ValueError, OverflowError):
                errors.append(f"collection manifest episode {episode_index} has invalid metrics.frames")
            else:
                if manifest_frames != int(episode_lengths[episode_index]):
                    errors.append(
                        f"collection manifest episode {episode_index} has "
                        f"{manifest_frames} frames, "
                        f"dataset has {episode_lengths[episode_index]}"
                    )
        try:
            source_period_ns = int(metrics.get("source_period_ns"))
            gap_count = int(metrics.get("timestamp_gap_count"))
        except (TypeError, ValueError, OverflowError):
            errors.append(
                f"collection manifest episode {episode_index} has invalid source clock metrics"
            )
        else:
            expected_period_ns = int(round(1.0e9 / DATASET_FPS))
            if source_period_ns != expected_period_ns or gap_count != 0:
                errors.append(
                    f"collection manifest episode {episode_index} source clock is "
                    f"period={source_period_ns} ns, gaps={gap_count}; expected "
                    f"{expected_period_ns} ns and zero gaps"
                )
        try:
            first_timestamp_ns = int(metrics.get("first_simulation_time_ns"))
            last_timestamp_ns = int(metrics.get("last_simulation_time_ns"))
            metric_frames = int(metrics.get("frames"))
        except (TypeError, ValueError, OverflowError):
            errors.append(
                f"collection manifest episode {episode_index} has invalid source timestamp bounds"
            )
        else:
            expected_elapsed_ns = max(metric_frames - 1, 0) * int(round(1.0e9 / DATASET_FPS))
            if last_timestamp_ns - first_timestamp_ns != expected_elapsed_ns:
                errors.append(
                    f"collection manifest episode {episode_index} source timestamp span is "
                    f"{last_timestamp_ns - first_timestamp_ns} ns, "
                    f"expected {expected_elapsed_ns} ns"
                )
            boundary = episode.get("capture_boundary_simulation_time_ns")
            try:
                boundary_ns = int(boundary)
            except (TypeError, ValueError, OverflowError):
                errors.append(
                    f"collection manifest episode {episode_index} has invalid capture boundary"
                )
            else:
                phase_ns = first_timestamp_ns - boundary_ns
                expected_period_ns = int(round(1.0e9 / DATASET_FPS))
                if phase_ns not in (0, expected_period_ns):
                    errors.append(
                        f"collection manifest episode {episode_index} first sample is "
                        f"{phase_ns} ns after capture boundary, expected 0 or "
                        f"{expected_period_ns} ns"
                    )
        for metric_name in (
            "duration_s",
            "maximum_position_error_m",
            "p99_position_error_m",
            "maximum_linear_speed_m_s",
            "p99_linear_speed_m_s",
            "maximum_angular_speed_rad_s",
            "p99_angular_speed_rad_s",
            "maximum_joint_speed_rad_s",
            "p99_joint_speed_rad_s",
        ):
            try:
                metric_value = float(metrics.get(metric_name))
            except (TypeError, ValueError, OverflowError):
                errors.append(f"collection manifest episode {episode_index} has invalid {metric_name}")
                continue
            if not math.isfinite(metric_value) or metric_value < 0.0:
                errors.append(
                    f"collection manifest episode {episode_index} {metric_name} "
                    "must be finite and non-negative"
                )
        if 0 <= episode_index < len(episode_lengths):
            expected_duration_s = max(int(episode_lengths[episode_index]) - 1, 0) / DATASET_FPS
            try:
                manifest_duration_s = float(metrics.get("duration_s"))
            except (TypeError, ValueError, OverflowError):
                pass
            else:
                if not math.isclose(
                    manifest_duration_s,
                    expected_duration_s,
                    rel_tol=0.0,
                    abs_tol=1.0e-8,
                ):
                    errors.append(
                        f"collection manifest episode {episode_index} duration is "
                        f"{manifest_duration_s:.9g} s, dataset implies {expected_duration_s:.9g} s"
                    )
        if computed_episode_metrics is not None and 0 <= episode_index < len(computed_episode_metrics):
            computed = computed_episode_metrics[episode_index]
            for metric_name in (
                "maximum_position_error_m",
                "p99_position_error_m",
                "maximum_linear_speed_m_s",
                "p99_linear_speed_m_s",
                "maximum_angular_speed_rad_s",
                "p99_angular_speed_rad_s",
                "maximum_joint_speed_rad_s",
                "p99_joint_speed_rad_s",
            ):
                try:
                    manifest_value = float(metrics.get(metric_name))
                    computed_value = float(computed[metric_name])
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                if not math.isclose(manifest_value, computed_value, rel_tol=1.0e-5, abs_tol=1.0e-7):
                    errors.append(
                        f"collection manifest episode {episode_index} {metric_name} is "
                        f"{manifest_value:.9g}, recomputed value is {computed_value:.9g}"
                    )
            if manifest_physics_speed_rad_s is not None:
                measured_joint_speed = float(computed["maximum_joint_speed_rad_s"])
                if measured_joint_speed > manifest_physics_speed_rad_s + 1.0e-3:
                    errors.append(
                        f"collection manifest episode {episode_index} measured joint speed is "
                        f"{measured_joint_speed:.9g} rad/s, above the recorded physical "
                        f"ceiling {manifest_physics_speed_rad_s:.9g} rad/s"
                    )
    if observed_indices != list(range(total_episodes)):
        errors.append("collection manifest episode_index values are not contiguous and ordered")
    summary = {
        "schema": payload.get("schema"),
        "collection_profile": payload.get("collection_profile"),
        "episodes": len(episodes),
        "git_commit": payload.get("git_commit"),
    }
    return summary, errors
