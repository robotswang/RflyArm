"""Offline validation for a finalized hover LeRobot v3 dataset.

This module deliberately keeps Isaac Sim and ROS out of the validation path.
LeRobot is imported only by :func:`validate_dataset`; the pure metadata,
episode, manifest, and numeric-table helpers are usable in lightweight tests.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .validate_manifest import validate_manifest_payload
from ..schema import (
    ACTION_KEY,
    COLLECTION_MANIFEST_FILENAME,
    DATASET_FPS,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_KEYS,
    IMAGE_WIDTH,
    ROBOT_TYPE,
    STATE_KEY,
    TASK_DESCRIPTION,
    lerobot_features,
    validate_state_action_pair,
)

STANDARD_FEATURES: dict[str, dict[str, object]] = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}
NUMERIC_KEYS = (STATE_KEY, ACTION_KEY, *STANDARD_FEATURES)
MAX_ERROR_DETAILS = 12
DEFAULT_MAX_P99_POSITION_ERROR_M = 0.015
DEFAULT_MAX_P99_LINEAR_SPEED_M_S = 0.025
DEFAULT_MAX_P99_ANGULAR_SPEED_RAD_S = 0.050


@dataclass(slots=True)
class EpisodeSummary:
    count: int = 0
    minimum_frames: int | None = None
    maximum_frames: int | None = None
    mean_frames: float | None = None
    minimum_duration_s: float | None = None
    maximum_duration_s: float | None = None
    mean_duration_s: float | None = None


@dataclass(slots=True)
class NumericSummary:
    rows_checked: int = 0
    maximum_joint_speed_rad_s: float | None = None
    maximum_episode_p99_position_error_m: float | None = None
    maximum_episode_p99_linear_speed_m_s: float | None = None
    maximum_episode_p99_angular_speed_rad_s: float | None = None


@dataclass(slots=True)
class ValidationReport:
    root: str
    repo_id: str = ""
    expected_episodes: int | None = 50
    total_episodes: int = 0
    total_frames: int = 0
    episode_summary: EpisodeSummary = field(default_factory=EpisodeSummary)
    numeric_summary: NumericSummary = field(default_factory=NumericSummary)
    decoded_sample_frames: int = 0
    decoded_images: int = 0
    manifest_path: str | None = None
    manifest_summary: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"ok": self.ok}


def _as_numpy(value: Any) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach().cpu().numpy()
    return np.asarray(value)


def _integer(value: Any, *, field_name: str, errors: list[str]) -> int | None:
    if isinstance(value, (bool, np.bool_)):
        errors.append(f"metadata {field_name} is not an integer: {value!r}")
        return None
    try:
        numeric = int(value)
    except (TypeError, ValueError, OverflowError):
        errors.append(f"metadata {field_name} is not an integer: {value!r}")
        return None
    if isinstance(value, (float, np.floating)) and not float(value).is_integer():
        errors.append(f"metadata {field_name} is not an integer: {value!r}")
        return None
    return numeric


def validate_metadata_payload(
    payload: Mapping[str, Any], *, expected_episodes: int | None = 50
) -> list[str]:
    """Validate the exact finalized LeRobot and hover feature metadata."""

    errors: list[str] = []
    if payload.get("codebase_version") != "v3.0":
        errors.append(
            "metadata codebase_version is "
            f"{payload.get('codebase_version')!r}, expected 'v3.0'"
        )
    fps = _integer(payload.get("fps"), field_name="fps", errors=errors)
    if fps is not None and fps != DATASET_FPS:
        errors.append(f"metadata fps is {fps}, expected {DATASET_FPS}")
    if payload.get("robot_type") != ROBOT_TYPE:
        errors.append(
            f"metadata robot_type is {payload.get('robot_type')!r}, expected {ROBOT_TYPE!r}"
        )

    total_episodes = _integer(
        payload.get("total_episodes"), field_name="total_episodes", errors=errors
    )
    total_frames = _integer(
        payload.get("total_frames"), field_name="total_frames", errors=errors
    )
    total_tasks = _integer(
        payload.get("total_tasks"), field_name="total_tasks", errors=errors
    )
    if total_episodes is not None:
        if total_episodes <= 0:
            errors.append("metadata total_episodes must be positive")
        if expected_episodes is not None and total_episodes != expected_episodes:
            errors.append(
                f"dataset has {total_episodes} episodes, expected {expected_episodes}"
            )
    if total_frames is not None and total_frames <= 0:
        errors.append("metadata total_frames must be positive")
    if total_tasks is not None and total_tasks != 1:
        errors.append(f"metadata total_tasks is {total_tasks}, expected 1")

    features = payload.get("features")
    if not isinstance(features, Mapping):
        errors.append("metadata features must be an object")
        return errors
    expected_features = lerobot_features() | STANDARD_FEATURES
    for key, expected in expected_features.items():
        actual = features.get(key)
        if not isinstance(actual, Mapping):
            errors.append(f"metadata is missing feature {key!r}")
            continue
        try:
            actual_shape = tuple(int(value) for value in actual.get("shape", ()))
        except (TypeError, ValueError, OverflowError):
            errors.append(f"metadata feature {key!r} has invalid shape {actual.get('shape')!r}")
            continue
        expected_shape = tuple(expected["shape"])
        if actual_shape != expected_shape:
            errors.append(
                f"metadata feature {key!r} shape is {actual_shape}, expected {expected_shape}"
            )
        if actual.get("dtype") != expected["dtype"]:
            errors.append(
                f"metadata feature {key!r} dtype is {actual.get('dtype')!r}, "
                f"expected {expected['dtype']!r}"
            )
        if actual.get("names") != expected.get("names"):
            errors.append(
                f"metadata feature {key!r} names are {actual.get('names')!r}, "
                f"expected {expected.get('names')!r}"
            )
        if key in IMAGE_KEYS:
            video_info = actual.get("info")
            if not isinstance(video_info, Mapping):
                errors.append(f"metadata video feature {key!r} has no codec information")
                continue
            expected_video_values = {
                "video.height": IMAGE_HEIGHT,
                "video.width": IMAGE_WIDTH,
                "video.channels": IMAGE_CHANNELS,
                "video.fps": DATASET_FPS,
            }
            for info_key, expected_value in expected_video_values.items():
                if video_info.get(info_key) != expected_value:
                    errors.append(
                        f"metadata {key!r} {info_key} is {video_info.get(info_key)!r}, "
                        f"expected {expected_value!r}"
                    )

    if total_episodes is not None:
        splits = payload.get("splits")
        expected_train_split = f"0:{total_episodes}"
        if not isinstance(splits, Mapping) or splits.get("train") != expected_train_split:
            actual_train_split = (
                None if not isinstance(splits, Mapping) else splits.get("train")
            )
            errors.append(
                f"metadata train split is {actual_train_split!r}, "
                f"expected {expected_train_split!r}"
            )
    return errors


def _sequence(columns: Mapping[str, Sequence[Any]], key: str, errors: list[str]) -> list[Any]:
    value = columns.get(key)
    if value is None:
        errors.append(f"episode metadata is missing column {key!r}")
        return []
    try:
        return list(value)
    except TypeError:
        errors.append(f"episode metadata column {key!r} is not a sequence")
        return []


def validate_episode_columns(
    columns: Mapping[str, Sequence[Any]],
    *,
    total_frames: int,
    fps: int = DATASET_FPS,
    expected_episodes: int | None = 50,
    minimum_duration_s: float = 1.0,
    maximum_duration_s: float = 40.0,
) -> tuple[EpisodeSummary, list[int], list[str]]:
    """Validate episode boundaries, lengths, tasks, and encoded video spans."""

    errors: list[str] = []
    if fps <= 0:
        return EpisodeSummary(), [], ["episode validation fps must be positive"]
    if minimum_duration_s < 0.0:
        errors.append("minimum episode duration cannot be negative")
    if maximum_duration_s <= minimum_duration_s:
        errors.append("maximum episode duration must exceed the minimum")

    raw_indices = _sequence(columns, "episode_index", errors)
    raw_lengths = _sequence(columns, "length", errors)
    raw_starts = _sequence(columns, "dataset_from_index", errors)
    raw_stops = _sequence(columns, "dataset_to_index", errors)
    episode_count = len(raw_indices)
    if expected_episodes is not None and episode_count != expected_episodes:
        errors.append(
            f"episode metadata has {episode_count} rows, expected {expected_episodes}"
        )
    for key, values in (
        ("length", raw_lengths),
        ("dataset_from_index", raw_starts),
        ("dataset_to_index", raw_stops),
    ):
        if len(values) != episode_count:
            errors.append(
                f"episode metadata column {key!r} has {len(values)} rows, expected {episode_count}"
            )
    if errors and not all(
        len(values) == episode_count for values in (raw_lengths, raw_starts, raw_stops)
    ):
        return EpisodeSummary(count=episode_count), [], errors

    converted_columns: list[list[int]] = []
    for label, raw_values in (
        ("episode_index", raw_indices),
        ("length", raw_lengths),
        ("dataset_from_index", raw_starts),
        ("dataset_to_index", raw_stops),
    ):
        converted: list[int] = []
        try:
            for value in raw_values:
                integer_value = int(value)
                if isinstance(value, (bool, np.bool_)) or integer_value != value:
                    raise ValueError
                converted.append(integer_value)
        except (TypeError, ValueError, OverflowError):
            errors.append(f"episode metadata column {label!r} must contain integers")
            return EpisodeSummary(count=episode_count), [], errors
        converted_columns.append(converted)
    indices, lengths, starts, stops = converted_columns

    expected_indices = list(range(episode_count))
    if indices != expected_indices:
        errors.append(
            f"episode_index values are not contiguous 0..{max(episode_count - 1, 0)}"
        )
    cursor = 0
    for episode_index, (length, start, stop) in enumerate(zip(lengths, starts, stops, strict=True)):
        if length <= 0:
            errors.append(f"episode {episode_index} has non-positive length {length}")
        if start != cursor:
            errors.append(
                f"episode {episode_index} starts at dataset index {start}, expected {cursor}"
            )
        if stop - start != length:
            errors.append(
                f"episode {episode_index} boundary length is {stop - start}, "
                f"metadata length is {length}"
            )
        cursor = stop
        duration_s = max(length - 1, 0) / fps
        if duration_s < minimum_duration_s:
            errors.append(
                f"episode {episode_index} duration is {duration_s:.3f} s, "
                f"below {minimum_duration_s:.3f} s"
            )
        if duration_s >= maximum_duration_s:
            errors.append(
                f"episode {episode_index} duration is {duration_s:.3f} s, "
                f"must be below {maximum_duration_s:.3f} s"
            )
    if cursor != total_frames:
        errors.append(
            f"episode boundaries end at frame {cursor}, metadata reports {total_frames} frames"
        )
    if sum(lengths) != total_frames:
        errors.append(
            f"episode lengths sum to {sum(lengths)}, metadata reports {total_frames} frames"
        )

    tasks = columns.get("tasks")
    if tasks is None:
        errors.append("episode metadata is missing column 'tasks'")
    elif len(tasks) != episode_count:
        errors.append(f"episode tasks has {len(tasks)} rows, expected {episode_count}")
    else:
        for episode_index, task_values in enumerate(tasks):
            if list(task_values) != [TASK_DESCRIPTION]:
                errors.append(
                    f"episode {episode_index} tasks are {list(task_values)!r}, "
                    f"expected {[TASK_DESCRIPTION]!r}"
                )

    for image_key in IMAGE_KEYS:
        from_key = f"videos/{image_key}/from_timestamp"
        to_key = f"videos/{image_key}/to_timestamp"
        from_values = columns.get(from_key)
        to_values = columns.get(to_key)
        if from_values is None or to_values is None:
            errors.append(f"episode metadata has no video span for {image_key!r}")
            continue
        if len(from_values) != episode_count or len(to_values) != episode_count:
            errors.append(f"episode video span count for {image_key!r} does not match episodes")
            continue
        for episode_index, (start_s, stop_s, length) in enumerate(
            zip(from_values, to_values, lengths, strict=True)
        ):
            try:
                start_value = float(start_s)
                stop_value = float(stop_s)
            except (TypeError, ValueError, OverflowError):
                errors.append(f"episode {episode_index} has invalid {image_key!r} video timestamps")
                continue
            expected_span = length / fps
            if not math.isfinite(start_value) or not math.isfinite(stop_value):
                errors.append(
                    f"episode {episode_index} has non-finite "
                    f"{image_key!r} video timestamps"
                )
            elif abs(start_value) > 1.0e-9 or not math.isclose(
                stop_value - start_value, expected_span, rel_tol=0.0, abs_tol=1.0e-6
            ):
                errors.append(
                    f"episode {episode_index} {image_key!r} video span is "
                    f"[{start_value:.6f}, {stop_value:.6f}], expected [0, {expected_span:.6f}]"
                )

    durations = [max(length - 1, 0) / fps for length in lengths]
    summary = EpisodeSummary(count=episode_count)
    if lengths:
        summary.minimum_frames = min(lengths)
        summary.maximum_frames = max(lengths)
        summary.mean_frames = float(np.mean(lengths))
        summary.minimum_duration_s = min(durations)
        summary.maximum_duration_s = max(durations)
        summary.mean_duration_s = float(np.mean(durations))
    return summary, lengths, errors


def _matrix(
    columns: Mapping[str, Any], key: str, rows: int, width: int, errors: list[str]
) -> np.ndarray | None:
    try:
        values = np.asarray(columns[key], dtype=np.float32)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        errors.append(f"failed to read numeric column {key!r}: {type(error).__name__}: {error}")
        return None
    if values.shape != (rows, width):
        errors.append(
            f"numeric column {key!r} has shape {values.shape}, "
            f"expected ({rows}, {width})"
        )
        return None
    return values


def _scalar_column(
    columns: Mapping[str, Any], key: str, rows: int, errors: list[str]
) -> np.ndarray | None:
    try:
        values = np.asarray(columns[key])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        errors.append(f"failed to read numeric column {key!r}: {type(error).__name__}: {error}")
        return None
    if values.shape == (rows, 1):
        values = values[:, 0]
    if values.shape != (rows,):
        errors.append(f"numeric column {key!r} has shape {values.shape}, expected ({rows},)")
        return None
    try:
        numeric = values.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as error:
        errors.append(f"numeric column {key!r} is not numeric: {type(error).__name__}: {error}")
        return None
    if not np.isfinite(numeric).all():
        errors.append(f"numeric column {key!r} contains non-finite values")
        return None
    return numeric


def compute_episode_numeric_metrics(
    states: np.ndarray, episode_lengths: Sequence[int], *, fps: int = DATASET_FPS
) -> list[dict[str, float | int]]:
    """Recompute disturbance and measured-joint metrics from stored states."""

    states = np.asarray(states, dtype=np.float64)
    expected_rows = sum(int(length) for length in episode_lengths)
    if states.shape != (expected_rows, 18):
        raise ValueError(
            f"states must have shape ({expected_rows}, 18), got {states.shape}"
        )
    if fps <= 0:
        raise ValueError("fps must be positive")

    def metric(values: np.ndarray) -> tuple[float, float]:
        if values.size == 0:
            return 0.0, 0.0
        return float(np.max(values)), float(np.quantile(values, 0.99))

    result: list[dict[str, float | int]] = []
    cursor = 0
    for length_value in episode_lengths:
        length = int(length_value)
        episode = states[cursor:cursor + length]
        position_errors = np.linalg.norm(episode[:, 0:3], axis=1)
        linear_speeds = np.linalg.norm(episode[:, 6:9], axis=1)
        angular_speeds = np.linalg.norm(episode[:, 9:12], axis=1)
        joint_speeds = (
            np.max(np.abs(np.diff(episode[:, 12:17], axis=0)), axis=1) * fps
            if length > 1
            else np.empty((0,), dtype=np.float64)
        )
        maximum_position, p99_position = metric(position_errors)
        maximum_linear, p99_linear = metric(linear_speeds)
        maximum_angular, p99_angular = metric(angular_speeds)
        maximum_joint, p99_joint = metric(joint_speeds)
        result.append(
            {
                "frames": length,
                "duration_s": max(length - 1, 0) / fps,
                "maximum_position_error_m": maximum_position,
                "p99_position_error_m": p99_position,
                "maximum_linear_speed_m_s": maximum_linear,
                "p99_linear_speed_m_s": p99_linear,
                "maximum_angular_speed_rad_s": maximum_angular,
                "p99_angular_speed_rad_s": p99_angular,
                "maximum_joint_speed_rad_s": maximum_joint,
                "p99_joint_speed_rad_s": p99_joint,
            }
        )
        cursor += length
    return result


def validate_numeric_columns(
    columns: Mapping[str, Any],
    *,
    episode_lengths: Sequence[int],
    fps: int = DATASET_FPS,
    maximum_p99_position_error_m: float | None = DEFAULT_MAX_P99_POSITION_ERROR_M,
    maximum_p99_linear_speed_m_s: float | None = DEFAULT_MAX_P99_LINEAR_SPEED_M_S,
    maximum_p99_angular_speed_rad_s: float | None = DEFAULT_MAX_P99_ANGULAR_SPEED_RAD_S,
) -> tuple[NumericSummary, list[str]]:
    """Inspect every stored numeric row and its episode-local clock/index contract."""

    errors: list[str] = []
    rows = int(sum(int(length) for length in episode_lengths))
    summary = NumericSummary(rows_checked=rows)
    states = _matrix(columns, STATE_KEY, rows, 18, errors)
    actions = _matrix(columns, ACTION_KEY, rows, 6, errors)
    scalar_columns = {
        key: _scalar_column(columns, key, rows, errors) for key in STANDARD_FEATURES
    }

    if states is not None and actions is not None:
        invalid_count = 0
        details: list[str] = []
        for row_index, (state, action) in enumerate(zip(states, actions, strict=True)):
            try:
                validate_state_action_pair(state.copy(), action.copy())
            except (TypeError, ValueError) as error:
                invalid_count += 1
                if len(details) < MAX_ERROR_DETAILS:
                    details.append(f"row {row_index}: {error}")
        if invalid_count:
            errors.append(
                f"{invalid_count} of {rows} state/action rows violate the hover 18D/6D contract; "
                + "; ".join(details)
            )

        episode_metrics = compute_episode_numeric_metrics(
            states, episode_lengths, fps=fps
        )
        summary.maximum_joint_speed_rad_s = max(
            float(metrics["maximum_joint_speed_rad_s"]) for metrics in episode_metrics
        )
        summary.maximum_episode_p99_position_error_m = max(
            float(metrics["p99_position_error_m"]) for metrics in episode_metrics
        )
        summary.maximum_episode_p99_linear_speed_m_s = max(
            float(metrics["p99_linear_speed_m_s"]) for metrics in episode_metrics
        )
        summary.maximum_episode_p99_angular_speed_rad_s = max(
            float(metrics["p99_angular_speed_rad_s"]) for metrics in episode_metrics
        )
        threshold_specs = (
            (
                "p99_position_error_m",
                maximum_p99_position_error_m,
                "position error",
                "m",
            ),
            (
                "p99_linear_speed_m_s",
                maximum_p99_linear_speed_m_s,
                "linear speed",
                "m/s",
            ),
            (
                "p99_angular_speed_rad_s",
                maximum_p99_angular_speed_rad_s,
                "angular speed",
                "rad/s",
            ),
        )
        for episode_index_value, metrics in enumerate(episode_metrics):
            for metric_key, limit, label, unit in threshold_specs:
                value = float(metrics[metric_key])
                if limit is not None and value > limit:
                    errors.append(
                        f"episode {episode_index_value} p99 {label} is {value:.9g} {unit}, "
                        f"above {limit:.9g} {unit}"
                    )

    timestamp = scalar_columns["timestamp"]
    frame_index = scalar_columns["frame_index"]
    episode_index = scalar_columns["episode_index"]
    index = scalar_columns["index"]
    task_index = scalar_columns["task_index"]
    if index is not None and not np.array_equal(index, np.arange(rows, dtype=np.float64)):
        errors.append("global index column is not exactly contiguous from 0")
    if task_index is not None and not np.array_equal(task_index, np.zeros(rows)):
        errors.append("task_index column must be exactly 0 for every row")

    cursor = 0
    for expected_episode, length in enumerate(episode_lengths):
        length = int(length)
        stop = cursor + length
        expected_frames = np.arange(length, dtype=np.float64)
        if frame_index is not None and not np.array_equal(
            frame_index[cursor:stop], expected_frames
        ):
            errors.append(f"episode {expected_episode} frame_index is not contiguous from 0")
        if episode_index is not None and not np.array_equal(
            episode_index[cursor:stop], np.full(length, expected_episode, dtype=np.float64)
        ):
            errors.append(f"episode {expected_episode} rows have incorrect episode_index values")
        if timestamp is not None:
            expected_timestamps = expected_frames / fps
            if not np.allclose(
                timestamp[cursor:stop], expected_timestamps, rtol=0.0, atol=1.0e-6
            ):
                maximum_error = float(
                    np.max(np.abs(timestamp[cursor:stop] - expected_timestamps))
                )
                errors.append(
                    f"episode {expected_episode} timestamp is not frame_index/{fps}; "
                    f"maximum error={maximum_error:.9g} s"
                )
        cursor = stop
    return summary, errors


def representative_frame_indices(
    episode_lengths: Sequence[int], *, samples_per_episode: int = 1
) -> list[int]:
    """Return deterministic global indices spread across every episode."""

    if samples_per_episode < 0:
        raise ValueError("samples_per_episode cannot be negative")
    result: list[int] = []
    offset = 0
    for length_value in episode_lengths:
        length = int(length_value)
        if length <= 0:
            raise ValueError("episode lengths must be positive")
        sample_count = min(samples_per_episode, length)
        if sample_count:
            local_indices = np.linspace(0, length - 1, num=sample_count)
            result.extend(offset + int(round(value)) for value in local_indices)
        offset += length
    return result


def _load_json_object(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("top-level JSON value must be an object")
    return payload


def _episode_columns(dataset: Any) -> dict[str, Sequence[Any]]:
    episodes = dataset.meta.episodes
    return {key: episodes[key] for key in episodes.column_names}


def _validate_task_table(dataset: Any) -> list[str]:
    errors: list[str] = []
    try:
        tasks = dataset.meta.tasks
        task_names = [str(value) for value in tasks.index.tolist()]
        task_indices = [int(value) for value in tasks["task_index"].tolist()]
    except Exception as error:
        return [f"failed to inspect task metadata: {type(error).__name__}: {error}"]
    if task_names != [TASK_DESCRIPTION] or task_indices != [0]:
        errors.append(
            f"task table is {list(zip(task_indices, task_names))!r}, "
            f"expected {[(0, TASK_DESCRIPTION)]!r}"
        )
    return errors


def _decode_representative_images(
    dataset: Any, indices: Sequence[int]
) -> tuple[int, int, list[str]]:
    errors: list[str] = []
    decoded_frames = 0
    decoded_images = 0
    for frame_index in indices:
        try:
            sample = dataset[int(frame_index)]
        except Exception as error:
            errors.append(
                f"failed to decode representative frame {frame_index}: "
                f"{type(error).__name__}: {error}"
            )
            continue
        decoded_frames += 1
        for image_key in IMAGE_KEYS:
            try:
                image = _as_numpy(sample[image_key])
            except Exception as error:
                errors.append(
                    f"failed to read decoded {image_key!r} at frame {frame_index}: "
                    f"{type(error).__name__}: {error}"
                )
                continue
            expected_shapes = (
                (IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH),
                (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS),
            )
            if image.shape not in expected_shapes or image.dtype != np.uint8:
                errors.append(
                    f"decoded {image_key!r} at frame {frame_index} has "
                    f"shape/dtype {image.shape}/{image.dtype}, expected "
                    f"{expected_shapes[0]} or {expected_shapes[1]}/uint8"
                )
                continue
            decoded_images += 1
    return decoded_frames, decoded_images, errors


def validate_dataset(
    *,
    root: str | Path,
    repo_id: str,
    expected_episodes: int | None = 50,
    minimum_duration_s: float = 1.0,
    maximum_duration_s: float = 40.0,
    maximum_p99_position_error_m: float | None = DEFAULT_MAX_P99_POSITION_ERROR_M,
    maximum_p99_linear_speed_m_s: float | None = DEFAULT_MAX_P99_LINEAR_SPEED_M_S,
    maximum_p99_angular_speed_rad_s: float | None = DEFAULT_MAX_P99_ANGULAR_SPEED_RAD_S,
    image_samples_per_episode: int = 1,
    decode_sample: bool | None = None,
    manifest_path: str | Path | None = None,
    require_manifest: bool = False,
) -> ValidationReport:
    """Reopen and exhaustively validate one finalized local dataset."""

    root_path = Path(root).resolve()
    report = ValidationReport(
        root=str(root_path), repo_id=str(repo_id), expected_episodes=expected_episodes
    )
    if expected_episodes is not None and expected_episodes <= 0:
        report.errors.append("expected_episodes must be positive or None")
        return report
    if image_samples_per_episode < 0:
        report.errors.append("image_samples_per_episode cannot be negative")
        return report
    if decode_sample is not None:
        if not isinstance(decode_sample, (bool, np.bool_)):
            report.errors.append("decode_sample must be boolean when provided")
            return report
        image_samples_per_episode = 1 if bool(decode_sample) else 0
    for threshold_name, threshold in (
        ("maximum_p99_position_error_m", maximum_p99_position_error_m),
        ("maximum_p99_linear_speed_m_s", maximum_p99_linear_speed_m_s),
        ("maximum_p99_angular_speed_rad_s", maximum_p99_angular_speed_rad_s),
    ):
        if threshold is not None and threshold <= 0.0:
            report.errors.append(f"{threshold_name} must be positive or None")
            return report

    info_path = root_path / "meta" / "info.json"
    try:
        info = _load_json_object(info_path)
    except Exception as error:
        report.errors.append(
            f"failed to read dataset metadata {info_path}: {type(error).__name__}: {error}"
        )
        return report
    report.errors.extend(
        validate_metadata_payload(info, expected_episodes=expected_episodes)
    )
    try:
        report.total_episodes = int(info.get("total_episodes", 0))
        report.total_frames = int(info.get("total_frames", 0))
    except (TypeError, ValueError, OverflowError):
        pass
    for required_path in (root_path / "meta" / "stats.json", root_path / "meta" / "tasks.parquet"):
        if not required_path.is_file():
            report.errors.append(f"finalized dataset file is missing: {required_path}")

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        dataset = LeRobotDataset(
            repo_id=repo_id,
            root=root_path,
            video_backend="pyav",
            return_uint8=True,
        )
    except Exception as error:
        report.errors.append(
            f"failed to reopen finalized LeRobot dataset: {type(error).__name__}: {error}"
        )
        return report

    loaded_total_episodes = int(getattr(dataset.meta, "total_episodes", -1))
    loaded_total_frames = int(getattr(dataset.meta, "total_frames", -1))
    if loaded_total_episodes != report.total_episodes:
        report.errors.append(
            f"LeRobot reports {loaded_total_episodes} episodes, metadata reports "
            f"{report.total_episodes}"
        )
    if loaded_total_frames != report.total_frames:
        report.errors.append(
            f"LeRobot reports {loaded_total_frames} frames, metadata reports "
            f"{report.total_frames}"
        )
    loaded_info = getattr(dataset.meta, "info", None)
    if loaded_info is not None:
        loaded_fps = int(getattr(loaded_info, "fps", -1))
        loaded_robot_type = getattr(loaded_info, "robot_type", None)
        if loaded_fps != DATASET_FPS:
            report.errors.append(
                f"LeRobot reports fps={loaded_fps}, expected {DATASET_FPS}"
            )
        if loaded_robot_type != ROBOT_TYPE:
            report.errors.append(
                f"LeRobot reports robot_type={loaded_robot_type!r}, expected {ROBOT_TYPE!r}"
            )

    report.errors.extend(_validate_task_table(dataset))
    try:
        episode_columns = _episode_columns(dataset)
        episode_summary, episode_lengths, episode_errors = validate_episode_columns(
            episode_columns,
            total_frames=report.total_frames,
            fps=DATASET_FPS,
            expected_episodes=expected_episodes,
            minimum_duration_s=minimum_duration_s,
            maximum_duration_s=maximum_duration_s,
        )
        report.episode_summary = episode_summary
        report.errors.extend(episode_errors)
    except Exception as error:
        report.errors.append(
            f"failed to inspect episode metadata: {type(error).__name__}: {error}"
        )
        episode_lengths = []

    computed_episode_metrics: list[dict[str, float | int]] | None = None
    if episode_lengths:
        try:
            raw = dataset.hf_dataset
            missing = [key for key in NUMERIC_KEYS if key not in raw.column_names]
            if missing:
                report.errors.append(f"numeric frame table is missing columns {missing!r}")
            else:
                columns = {key: raw[key] for key in NUMERIC_KEYS}
                numeric_summary, numeric_errors = validate_numeric_columns(
                    columns,
                    episode_lengths=episode_lengths,
                    fps=DATASET_FPS,
                    maximum_p99_position_error_m=maximum_p99_position_error_m,
                    maximum_p99_linear_speed_m_s=maximum_p99_linear_speed_m_s,
                    maximum_p99_angular_speed_rad_s=maximum_p99_angular_speed_rad_s,
                )
                report.numeric_summary = numeric_summary
                report.errors.extend(numeric_errors)
                states = np.asarray(columns[STATE_KEY], dtype=np.float32)
                if states.shape == (sum(episode_lengths), 18):
                    computed_episode_metrics = compute_episode_numeric_metrics(
                        states, episode_lengths, fps=DATASET_FPS
                    )
        except Exception as error:
            report.errors.append(
                f"failed to validate numeric frame tables: {type(error).__name__}: {error}"
            )

        try:
            indices = representative_frame_indices(
                episode_lengths, samples_per_episode=image_samples_per_episode
            )
            decoded_frames, decoded_images, decode_errors = (
                _decode_representative_images(dataset, indices)
            )
            report.decoded_sample_frames = decoded_frames
            report.decoded_images = decoded_images
            report.errors.extend(decode_errors)
        except Exception as error:
            report.errors.append(
                "failed to select/decode representative images: "
                f"{type(error).__name__}: {error}"
            )

    explicit_manifest = manifest_path is not None
    selected_manifest = (
        Path(manifest_path).resolve()
        if explicit_manifest
        else root_path / COLLECTION_MANIFEST_FILENAME
    )
    if not selected_manifest.is_file() and not explicit_manifest:
        metadata_manifest = root_path / "meta" / COLLECTION_MANIFEST_FILENAME
        if metadata_manifest.is_file():
            selected_manifest = metadata_manifest
    if selected_manifest.is_file():
        report.manifest_path = str(selected_manifest)
        try:
            manifest = _load_json_object(selected_manifest)
            manifest_summary, manifest_errors = validate_manifest_payload(
                manifest,
                dataset_name=root_path.name,
                total_episodes=report.total_episodes,
                episode_lengths=episode_lengths,
                computed_episode_metrics=computed_episode_metrics,
                dataset_root=root_path,
            )
            report.manifest_summary = manifest_summary
            report.errors.extend(manifest_errors)
        except Exception as error:
            report.errors.append(
                f"failed to read collection manifest {selected_manifest}: "
                f"{type(error).__name__}: {error}"
            )
    elif explicit_manifest or require_manifest:
        report.errors.append(f"collection manifest is missing: {selected_manifest}")
    else:
        report.warnings.append(
            f"optional collection manifest not found at {selected_manifest}; "
            "collection settings and source-clock metrics were not cross-checked"
        )
    return report


__all__ = [
    "DEFAULT_MAX_P99_ANGULAR_SPEED_RAD_S",
    "DEFAULT_MAX_P99_LINEAR_SPEED_M_S",
    "DEFAULT_MAX_P99_POSITION_ERROR_M",
    "EpisodeSummary",
    "NumericSummary",
    "ValidationReport",
    "compute_episode_numeric_metrics",
    "representative_frame_indices",
    "validate_dataset",
    "validate_episode_columns",
    "validate_manifest_payload",
    "validate_metadata_payload",
    "validate_numeric_columns",
]
