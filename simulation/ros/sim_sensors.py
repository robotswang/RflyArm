"""Flight-base IMU, local WGS84 fixes, and measured task-object poses."""

from collections import deque
import json
import math

import numpy as np
import torch
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from std_msgs.msg import String

from rflyarm.core.transforms import rotation_matrix_from_quaternion
from simulation.ros.contract import FRAMES, TOPICS


# Synthetic map origin, unrelated to the machine's physical location. Use the
# WGS84 meridian and prime-vertical radii for the room-scale ENU tangent plane.
_LAT_DEG, _LON_DEG = 40.0, 116.0
_LAT_RAD = math.radians(_LAT_DEG)
_A, _E2 = 6378137.0, 6.6943799901413165e-3
_W = math.sqrt(1.0 - _E2 * math.sin(_LAT_RAD) ** 2)
_EAST_RADIUS = _A / _W * math.cos(_LAT_RAD)
_NORTH_RADIUS = _A * (1.0 - _E2) / _W**3


def _covariance(std):
    variance = float(std) ** 2
    return [variance, 0.0, 0.0, 0.0, variance, 0.0, 0.0, 0.0, variance]


class SimSensors:
    """Sample one physical state, then deliver noisy measurements in sim time."""

    def __init__(self, node, scene, vehicle, dt):
        qos = QoSProfile(
            depth=10, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.imu = node.create_publisher(Imu, TOPICS.imu_data, qos)
        self.gnss = node.create_publisher(NavSatFix, TOPICS.gnss_fix, qos)
        self.objects = node.create_publisher(String, TOPICS.ground_truth_objects, qos)
        self.targets = {name: scene[name] for name in ("ceiling_bulb", "ceiling_socket")}
        self.dt = dt
        self.reset(vehicle, {})

    def reset(self, vehicle, config):
        self.flight = vehicle.flight
        self.previous_step = 0
        self.previous_velocity = np.asarray(self.flight.state()[2][0].tolist())
        self.seed = None
        self.delay_ns = None
        self.pending = deque()
        self.configure(config)

    def configure(self, config):
        seed = config.get("seed", 0)
        delay_ns = int(config.get("sensor_delay_ms", 0) * 1_000_000)
        imu = (config.get("imu_enabled", True), config.get("imu_noise_std", 0.0))
        gnss = (config.get("gnss_enabled", True), config.get("gnss_noise_m", 0.0))
        if seed != self.seed:
            # Disabling one sensor must not change the other sensor's sequence.
            streams = np.random.SeedSequence(seed).spawn(2)
            self.imu_rng, self.gnss_rng = (np.random.default_rng(s) for s in streams)
        if seed != self.seed or delay_ns != self.delay_ns:
            self.pending.clear()
        else:
            # Discard stale samples when their source is disabled/reconfigured.
            self.pending = deque(
                item for item in self.pending
                if (item[1] is self.imu and imu == self.imu_config)
                or (item[1] is self.gnss and gnss == self.gnss_config)
            )
        self.seed, self.delay_ns = seed, delay_ns
        self.imu_config, self.gnss_config = imu, gnss

    def _imu(self, stamp, quaternion, rates, acceleration):
        std = self.imu_config[1]
        # Differentiate measured CoM velocity over the actual sample interval.
        # A stationary, upright IMU reads +g, while a free-falling IMU reads zero.
        specific_force = rotation_matrix_from_quaternion(quaternion).T @ (
            acceleration + [0.0, 0.0, self.flight.gravity]
        )
        msg = Imu()
        msg.header.stamp, msg.header.frame_id = stamp, FRAMES.flight_base
        q = msg.orientation
        q.x, q.y, q.z, q.w = quaternion
        omega, accel = msg.angular_velocity, msg.linear_acceleration
        omega.x, omega.y, omega.z = (rates + self.imu_rng.normal(0, std, 3)).tolist()
        accel.x, accel.y, accel.z = (specific_force + self.imu_rng.normal(0, std, 3)).tolist()
        msg.angular_velocity_covariance = _covariance(std)
        msg.linear_acceleration_covariance = _covariance(std)
        return msg

    def _gnss(self, stamp, position):
        std = self.gnss_config[1]
        east, north, up = (position + self.gnss_rng.normal(0, std, 3)).tolist()
        msg = NavSatFix()
        msg.header.stamp, msg.header.frame_id = stamp, FRAMES.flight_base
        msg.status.status = NavSatStatus.STATUS_FIX
        msg.status.service = NavSatStatus.SERVICE_GPS
        msg.latitude = _LAT_DEG + math.degrees(north / _NORTH_RADIUS)
        msg.longitude = _LON_DEG + math.degrees(east / _EAST_RADIUS)
        msg.altitude = up
        msg.position_covariance = _covariance(std)
        msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        return msg

    def publish(self, stamp, episode_id, step):
        now = stamp.sec * 1_000_000_000 + stamp.nanosec
        # One device-to-host copy including both actors' link positions and
        # velocities. PhysX reports quaternions in x,y,z,w order.
        parts = list(self.flight.state())
        for target in self.targets.values():
            parts.extend((target.data.root_link_pose_w.torch, target.data.root_link_vel_w.torch))
        widths = [part.shape[-1] for part in parts]
        sample = torch.cat(parts, dim=-1)[0].cpu().split(widths)
        position, quaternion, velocity, rates, *actors = (part.tolist() for part in sample)
        elapsed = (step - self.previous_step) * self.dt
        velocity = np.asarray(velocity)
        acceleration = (velocity - self.previous_velocity) / elapsed if elapsed > 0 else np.zeros(3)
        self.previous_step, self.previous_velocity = step, velocity

        due = now + self.delay_ns
        if self.imu_config[0]:
            self.pending.append((due, self.imu, self._imu(stamp, quaternion, rates, acceleration)))
        if self.gnss_config[0]:
            self.pending.append((due, self.gnss, self._gnss(stamp, position)))
        while self.pending and self.pending[0][0] <= now:
            _, publisher, message = self.pending.popleft()
            publisher.publish(message)

        objects = []
        for name, pose, twist in zip(self.targets, actors[::2], actors[1::2], strict=True):
            objects.append({
                "id": name, "position_m": pose[:3], "orientation_xyzw": pose[3:],
                "linear_velocity_mps": twist[:3], "angular_velocity_radps": twist[3:],
            })
        payload = {
            "sim_time_ns": now, "episode_id": episode_id, "step": step,
            "frame_id": FRAMES.map, "objects": objects,
        }
        self.objects.publish(String(data=json.dumps(payload, allow_nan=False, separators=(",", ":"))))
