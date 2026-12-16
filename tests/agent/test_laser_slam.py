"""Geometric tests run without Isaac Sim, ROS 2, or synthetic odometry inputs."""

import json
import math
import unittest

import numpy as np


def room_scan(seed, x, y, yaw, roll=0):
    """Independently sample four walls and the floor with noisy XYZ returns."""
    rng = np.random.default_rng(seed)
    points = rng.uniform((-8, -6, -1.1), (9, 8, 2), size=(18000, 3))
    for i, value in enumerate((-8, 9, -6, 8)):
        points[i * 3000:(i + 1) * 3000, i // 2] = value
    points[12000:, 2] = -1.1
    points[:, :2] -= (x, y)
    for angle, dim in [(yaw, 0), (roll, 1)]:
        c, s = math.cos(angle), math.sin(angle)
        points[:, dim:dim + 2] = points[:, dim:dim + 2] @ np.array([[c, -s], [s, c]])
    points += rng.normal(0, 0.009, points.shape)
    return points.astype(np.float32)


class TestLaserSLAM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The console runs projects in system Python without user site packages.
        # Keep collection of unrelated tests independent of its optional wheels.
        try:
            import cv2  # noqa: F401
            import scipy.spatial  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"LiDAR project environment unavailable: {exc}") from exc
        from rflyarm.agent.runtime.laser_slam import LaserSLAM
        cls.slam_type = LaserSLAM

    def test_metric_trajectory_from_point_clouds(self):
        slam = self.slam_type()
        for i, target in enumerate([(0, 0, 0), (-0.35, 0, 0.04), (-1, 0, 0.09),
                                    (-1, 0.65, 0.02), (0, 0.65, -0.02), (0, 0, 0)]):
            scan = room_scan(i, *target, roll=0.07 * math.sin(i))
            self.assertTrue(slam.update(scan), slam.last_error)
            np.testing.assert_allclose(slam.trajectory[-1], target, atol=0.035)
        metrics = slam.metrics()
        json.dumps(metrics, allow_nan=False)
        self.assertAlmostEqual(metrics["path_length_m"], 3.3, delta=0.08)
        self.assertEqual(metrics["accepted_frames"], 6)
        self.assertGreater(metrics["map_cells"], 500)
        image = slam.render()
        self.assertEqual(image.shape, (680, 960, 3))
        self.assertEqual(image.dtype, np.uint8)

    def test_reject_ambiguous_and_invalid_data_without_changing_map(self):
        slam = self.slam_type()
        self.assertFalse(slam.update(np.full((80, 3), np.nan)))
        self.assertTrue(slam.update(room_scan(11, 0, 0, 0)))
        previous = slam.metrics()
        wall = np.column_stack((np.full(400, 4), np.linspace(-4, 4, 400), np.zeros(400)))
        self.assertFalse(slam.update(wall))
        self.assertEqual(slam.metrics()["map_cells"], previous["map_cells"])
        self.assertEqual(slam.trajectory, [(0.0, 0.0, 0.0)])
        self.assertEqual(slam.metrics()["rejected_frames"], 2)
        self.assertTrue(slam.update(room_scan(12, 0.2, -0.2, 0.01)))
        self.assertIsNone(slam.last_error)
