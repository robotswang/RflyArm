from __future__ import annotations

import sys
import unittest
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bulb_removal_hover_il.dataset.validate import (  # noqa: E402
    representative_frame_indices,
    validate_episode_columns,
    validate_manifest_payload,
    validate_metadata_payload,
    validate_numeric_columns,
)
from bulb_removal_hover_il.schema import (  # noqa: E402
    COLLECTION_MANIFEST_SCHEMA,
    COLLECTION_PROFILE,
    DATASET_CONTRACT,
    DATASET_FPS,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_KEYS,
    IMAGE_WIDTH,
    ROBOT_TYPE,
    TASK_DESCRIPTION,
    lerobot_features,
)


def valid_metadata(*, episodes: int = 2, frames: int = 112) -> dict[str, object]:
    features = lerobot_features()
    for key in IMAGE_KEYS:
        features[key]["info"] = {
            "video.height": IMAGE_HEIGHT,
            "video.width": IMAGE_WIDTH,
            "video.channels": IMAGE_CHANNELS,
            "video.fps": DATASET_FPS,
        }
    features.update(
        {
            "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
            "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
            "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
            "index": {"dtype": "int64", "shape": (1,), "names": None},
            "task_index": {"dtype": "int64", "shape": (1,), "names": None},
        }
    )
    return {
        "codebase_version": "v3.0",
        "fps": DATASET_FPS,
        "features": features,
        "total_episodes": episodes,
        "total_frames": frames,
        "total_tasks": 1,
        "robot_type": ROBOT_TYPE,
        "splits": {"train": f"0:{episodes}"},
    }


def valid_episode_columns(lengths: list[int]) -> dict[str, list[object]]:
    starts: list[int] = []
    stops: list[int] = []
    cursor = 0
    for length in lengths:
        starts.append(cursor)
        cursor += length
        stops.append(cursor)
    columns: dict[str, list[object]] = {
        "episode_index": list(range(len(lengths))),
        "length": lengths,
        "dataset_from_index": starts,
        "dataset_to_index": stops,
        "tasks": [[TASK_DESCRIPTION] for _ in lengths],
    }
    for key in IMAGE_KEYS:
        columns[f"videos/{key}/from_timestamp"] = [0.0 for _ in lengths]
        columns[f"videos/{key}/to_timestamp"] = [
            length / DATASET_FPS for length in lengths
        ]
    return columns


def valid_numeric_columns(lengths: list[int]) -> dict[str, np.ndarray]:
    rows = sum(lengths)
    states = np.zeros((rows, 18), dtype=np.float32)
    actions = np.zeros((rows, 6), dtype=np.float32)
    actions[:, 5] = 1.0
    timestamps: list[float] = []
    frame_indices: list[int] = []
    episode_indices: list[int] = []
    for episode_index, length in enumerate(lengths):
        timestamps.extend(np.arange(length, dtype=np.float64) / DATASET_FPS)
        frame_indices.extend(range(length))
        episode_indices.extend([episode_index] * length)
    return {
        "observation.state": states,
        "action": actions,
        "timestamp": np.asarray(timestamps, dtype=np.float32),
        "frame_index": np.asarray(frame_indices, dtype=np.int64),
        "episode_index": np.asarray(episode_indices, dtype=np.int64),
        "index": np.arange(rows, dtype=np.int64),
        "task_index": np.zeros(rows, dtype=np.int64),
    }


class MetadataValidationTest(unittest.TestCase):
    def test_exact_metadata_contract_passes(self) -> None:
        self.assertEqual(validate_metadata_payload(valid_metadata(), expected_episodes=2), [])

    def test_wrong_state_names_and_episode_count_fail(self) -> None:
        metadata = valid_metadata()
        metadata["total_episodes"] = 1
        metadata["splits"] = {"train": "0:1"}
        metadata["features"]["observation.state"]["names"] = ["wrong"] * 18
        errors = validate_metadata_payload(metadata, expected_episodes=2)
        self.assertTrue(any("expected 2" in error for error in errors))
        self.assertTrue(any("observation.state" in error and "names" in error for error in errors))


class EpisodeValidationTest(unittest.TestCase):
    def test_layout_and_duration_pass(self) -> None:
        lengths = [51, 61]
        summary, observed_lengths, errors = validate_episode_columns(
            valid_episode_columns(lengths),
            total_frames=sum(lengths),
            expected_episodes=2,
            minimum_duration_s=1.0,
            maximum_duration_s=40.0,
        )
        self.assertEqual(errors, [])
        self.assertEqual(observed_lengths, lengths)
        self.assertEqual(summary.minimum_duration_s, 1.0)

    def test_gap_and_too_long_episode_fail(self) -> None:
        lengths = [2001]
        columns = valid_episode_columns(lengths)
        columns["dataset_from_index"] = [1]
        _, _, errors = validate_episode_columns(
            columns,
            total_frames=sum(lengths),
            expected_episodes=1,
            maximum_duration_s=40.0,
        )
        self.assertTrue(any("starts at dataset index" in error for error in errors))
        self.assertTrue(any("must be below 40.000" in error for error in errors))


class NumericValidationTest(unittest.TestCase):
    def test_every_numeric_row_and_clock_pass(self) -> None:
        lengths = [3, 4]
        summary, errors = validate_numeric_columns(
            valid_numeric_columns(lengths), episode_lengths=lengths
        )
        self.assertEqual(errors, [])
        self.assertEqual(summary.rows_checked, 7)
        self.assertEqual(summary.maximum_joint_speed_rad_s, 0.0)

    def test_state_action_mismatch_and_timestamp_gap_fail(self) -> None:
        lengths = [3]
        columns = valid_numeric_columns(lengths)
        columns["action"][1, 0] = 0.1
        columns["timestamp"][2] = 0.06
        _, errors = validate_numeric_columns(columns, episode_lengths=lengths)
        self.assertTrue(any("state/action rows" in error for error in errors))
        self.assertTrue(any("timestamp is not" in error for error in errors))

    def test_episode_disturbance_p99_limit_is_enforced(self) -> None:
        lengths = [101]
        columns = valid_numeric_columns(lengths)
        columns["observation.state"][:, 0] = 0.016
        _, errors = validate_numeric_columns(columns, episode_lengths=lengths)
        self.assertTrue(any("p99 position error" in error for error in errors))


class ManifestAndSamplingTest(unittest.TestCase):
    def test_manifest_metrics_match_dataset(self) -> None:
        lengths = [51, 61]
        episodes = []
        for episode_index, length in enumerate(lengths):
            episodes.append(
                {
                    "episode_index": episode_index,
                    "platform_offset_m": {"x": 0.0, "y": 0.0},
                    "rotation_rad": 0.6,
                    "capture_boundary_simulation_time_ns": 100_000_000,
                    "result_file": f"collection/episodes/episode-{episode_index:06d}.json",
                    "recovered_after_interruption": False,
                    "completed_at_unix_s": 1.0,
                    "simulator_metrics": {
                        "maximum_platform_position_error_m": 0.01,
                        "maximum_platform_linear_speed_m_s": 0.02,
                        "maximum_platform_angular_speed_rad_s": 0.03,
                        "maximum_position_deviation_m": 0.001,
                    },
                    "metrics": {
                        "frames": length,
                        "duration_s": (length - 1) / DATASET_FPS,
                        "first_simulation_time_ns": 100_000_000,
                        "last_simulation_time_ns": 100_000_000
                        + (length - 1) * 20_000_000,
                        "source_period_ns": 20_000_000,
                        "timestamp_gap_count": 0,
                        "maximum_position_error_m": 0.01,
                        "p99_position_error_m": 0.009,
                        "maximum_linear_speed_m_s": 0.02,
                        "p99_linear_speed_m_s": 0.019,
                        "maximum_angular_speed_rad_s": 0.03,
                        "p99_angular_speed_rad_s": 0.029,
                        "maximum_joint_speed_rad_s": 0.5,
                        "p99_joint_speed_rad_s": 0.49,
                    },
                }
            )
        manifest = {
            "schema": COLLECTION_MANIFEST_SCHEMA,
            "collection_profile": COLLECTION_PROFILE,
            "dataset_name": "rflyarm_bulb_remove_hover_v3",
            "dataset_contract": DATASET_CONTRACT,
            "robot_type": ROBOT_TYPE,
            "fps": DATASET_FPS,
            "repo_id": "local/rflyarm_bulb_remove_hover_v3",
            "target_episodes": 2,
            "committed_episodes": 2,
            "source_period_ns": 20_000_000,
            "strict_source_timestamps": True,
            "capture_handshake_schema": "rflyarm_il_capture_handshake_v1",
            "git_commit": "a" * 40,
            "created_at_unix_s": 1.0,
            "updated_at_unix_s": 2.0,
            "randomization": {
                "enabled": False,
                "seed": 20260827,
                "nominal_episodes": 2,
                "algorithm": "nominal_then_latin_hypercube_v1",
                "x_range_m": [-0.005, 0.005],
                "y_range_m": [-0.010, 0.0],
                "schedule_sha256": hashlib.sha256(
                    json.dumps(
                        [(0.0, 0.0), (0.0, 0.0)],
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode("utf-8")
                ).hexdigest(),
                "schedule": [
                    {"episode_index": 0, "dx_m": 0.0, "dy_m": 0.0},
                    {"episode_index": 1, "dx_m": 0.0, "dy_m": 0.0},
                ],
            },
            "control_profile": {
                "arm_command_speed_rad_s": 0.5,
                "arm_physics_speed_rad_s": 0.6,
                "arm_command_step_rad_at_50_hz": 0.01,
                "environment": {
                    "RFLYARM_HOVER_ARM_MAX_SPEED_RAD_S": "0.5",
                    "RFLYARM_HOVER_ARM_PHYSICS_MAX_SPEED_RAD_S": "0.6",
                },
            },
            "episodes": episodes,
        }
        summary, errors = validate_manifest_payload(
            manifest,
            dataset_name="rflyarm_bulb_remove_hover_v3",
            total_episodes=2,
            episode_lengths=lengths,
        )
        self.assertEqual(errors, [])
        self.assertEqual(summary["episodes"], 2)

    def test_representative_indices_cover_each_episode(self) -> None:
        self.assertEqual(
            representative_frame_indices([5, 4], samples_per_episode=3),
            [0, 2, 4, 5, 7, 8],
        )


if __name__ == "__main__":
    unittest.main()
