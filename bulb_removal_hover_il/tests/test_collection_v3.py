from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


record = _load_script("record_hover_dataset")
node = _load_script("record_hover_dataset_node")

from bulb_removal_hover_il.hover_control import resolve_hover_arm_speed_config
from bulb_removal_hover_il.dataset.writer import DatasetWriterService
from bulb_removal_hover_il.schema import (
    DEFAULT_DATASET_NAME,
    is_incompatible_dataset_name,
)


class DatasetVersionTests(unittest.TestCase):
    def test_v3_is_default_and_v2_is_read_only(self) -> None:
        self.assertEqual(DEFAULT_DATASET_NAME, "rflyarm_bulb_remove_hover_v3")
        self.assertFalse(is_incompatible_dataset_name(DEFAULT_DATASET_NAME))
        self.assertTrue(is_incompatible_dataset_name("rflyarm_bulb_remove_hover_v2"))
        self.assertTrue(
            is_incompatible_dataset_name("rflyarm_bulb_remove_hover_v2_pilot_05")
        )
        self.assertTrue(is_incompatible_dataset_name("rflyarm_bulb_remove_hover_v4"))
        self.assertFalse(
            is_incompatible_dataset_name("rflyarm_bulb_remove_hover_v3_pilot_05")
        )

    def test_writer_rejects_v2_before_importing_lerobot(self) -> None:
        service = DatasetWriterService(
            root=Path("/tmp/rflyarm_bulb_remove_hover_v2"),
            repo_id="local/rflyarm_bulb_remove_hover_v2",
        )
        with self.assertRaisesRegex(ValueError, "writable v3 dataset"):
            service._open_dataset()


class ScheduleTests(unittest.TestCase):
    def test_schedule_is_deterministic_nominal_then_stratified(self) -> None:
        first = record.build_platform_offset_schedule(
            total_episodes=50,
            nominal_episodes=10,
            seed=20260827,
            randomize=True,
        )
        second = record.build_platform_offset_schedule(
            total_episodes=50,
            nominal_episodes=10,
            seed=20260827,
            randomize=True,
        )
        self.assertEqual(first, second)
        self.assertEqual(first[:10], [(0.0, 0.0)] * 10)
        self.assertEqual(len(first), 50)
        for dx, dy in first[10:]:
            self.assertGreaterEqual(dx, record.PLATFORM_X_OFFSET_MIN_M)
            self.assertLessEqual(dx, record.PLATFORM_X_OFFSET_MAX_M)
            self.assertGreaterEqual(dy, record.PLATFORM_Y_OFFSET_MIN_M)
            self.assertLessEqual(dy, record.PLATFORM_Y_OFFSET_MAX_M)

    def test_pilot_can_disable_randomization(self) -> None:
        self.assertEqual(
            record.build_platform_offset_schedule(
                total_episodes=3,
                nominal_episodes=3,
                seed=7,
                randomize=False,
            ),
            [(0.0, 0.0)] * 3,
        )


class TimestampAndMetricTests(unittest.TestCase):
    def test_joiner_missing_stream_diagnostic_is_read_only(self) -> None:
        from bulb_removal_hover_il.ros_observation import TimestampFrameJoiner

        joiner = TimestampFrameJoiner()
        joiner._streams["pose"][100] = object()
        joiner._streams["joint_state"][100] = object()
        self.assertEqual(
            joiner.missing_streams(100),
            (
                "drone_velocity",
                "observation.images.head",
                "observation.images.hand",
            ),
        )
        self.assertEqual(
            joiner.pending_timestamp_bounds()["pose"],
            (100, 100),
        )
        self.assertEqual(len(joiner._streams["pose"]), 1)

    def test_strict_sample_clock_rejects_any_gap(self) -> None:
        clock = node.StrictSampleClock()
        clock.accept(100_000_000)
        clock.accept(120_000_000)
        with self.assertRaisesRegex(RuntimeError, "source sample gap"):
            clock.accept(160_000_000)

    def test_episode_metrics_include_p99_and_exact_period(self) -> None:
        metrics = node.EpisodeMetrics()
        state = np.zeros(18, dtype=np.float32)
        metrics.add(100_000_000, state)
        state[6] = 0.02
        state[12] = 0.01
        metrics.add(120_000_000, state)
        payload = metrics.to_payload()
        self.assertEqual(payload["frames"], 2)
        self.assertAlmostEqual(payload["duration_s"], 0.02)
        self.assertEqual(payload["source_period_ns"], 20_000_000)
        self.assertEqual(payload["timestamp_gap_count"], 0)
        self.assertGreater(payload["p99_linear_speed_m_s"], 0.0)
        self.assertAlmostEqual(payload["maximum_joint_speed_rad_s"], 0.5)


class ManifestTests(unittest.TestCase):
    def test_new_manifest_does_not_precreate_dataset_root(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "rflyarm_bulb_remove_hover_v3_pilot_05"
            schedule = [(0.0, 0.0)] * 3
            path, manifest = record._open_manifest(
                root=root,
                dataset_name=root.name,
                committed=0,
                total_episodes=3,
                seed=1,
                nominal_episodes=3,
                randomize=False,
                schedule=schedule,
                speed_config=resolve_hover_arm_speed_config(command_speed_rad_s=0.5),
            )
            self.assertFalse(root.exists())
            self.assertFalse(path.exists())
            self.assertEqual(
                manifest["control_profile"]["arm_command_speed_rad_s"], 0.5
            )

    def test_manifest_can_recover_committed_episode_from_sidecar(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "rflyarm_bulb_remove_hover_v3_pilot_03"
            schedule = [(0.0, 0.0)]
            result_path = record._episode_result_path(root, 0)
            record._write_json_atomic(
                result_path,
                {
                    "schema": record.EPISODE_RESULT_SCHEMA,
                    "episode_index": 0,
                    "rotation_rad": 0.6,
                    "capture_boundary_simulation_time_ns": 100_000_000,
                    "metrics": {"frames": 2, "timestamp_gap_count": 0},
                    "simulator_metrics": {},
                    "written_at_unix_s": 1.0,
                },
            )
            path, manifest = record._open_manifest(
                root=root,
                dataset_name=root.name,
                committed=1,
                total_episodes=1,
                seed=1,
                nominal_episodes=1,
                randomize=False,
                schedule=schedule,
                speed_config=resolve_hover_arm_speed_config(command_speed_rad_s=0.3),
            )
            self.assertTrue(path.is_file())
            self.assertEqual(manifest["committed_episodes"], 1)
            self.assertTrue(manifest["episodes"][0]["recovered_after_interruption"])


if __name__ == "__main__":
    unittest.main()
