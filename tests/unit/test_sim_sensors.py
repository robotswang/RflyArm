"""Exercise actual ROS messages with CPU tensors and no live ROS graph."""

import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from simulation.ros.contract import TOPICS


pytestmark = pytest.mark.ros


@pytest.fixture
def sample():
    pytest.importorskip("rclpy")
    from builtin_interfaces.msg import Time
    from simulation.ros.sim_sensors import SimSensors

    def actor(x):
        return SimpleNamespace(data=SimpleNamespace(
            root_link_pose_w=SimpleNamespace(torch=torch.tensor([[x, 2., 3., 0., 0., 0., 1.]])),
            root_link_vel_w=SimpleNamespace(torch=torch.tensor([[0., 1., 2., 3., 4., 5.]])),
        ))

    scene = {"ceiling_bulb": actor(1.), "ceiling_socket": actor(4.)}
    state = [
        torch.zeros(1, 3), torch.tensor([[0., 0., 0., 1.]]),
        torch.zeros(1, 3), torch.tensor([[1., 2., 3.]]),
    ]
    vehicle = SimpleNamespace(flight=SimpleNamespace(gravity=9.81, state=lambda: state))
    node = Mock()
    node.create_publisher.side_effect = lambda *args: Mock()
    sensors = SimSensors(node, scene, vehicle, dt=0.004)
    assert [call.args[1] for call in node.create_publisher.call_args_list] == [
        TOPICS.imu_data, TOPICS.gnss_fix, TOPICS.ground_truth_objects,
    ]

    def publish(step):
        sensors.publish(Time(sec=1, nanosec=step * 4_000_000), 42, step)

    return sensors, vehicle, state, publish


def test_stationary_fix_and_ground_truth(sample):
    sensors, _, state, publish = sample
    state[0][0, 2] = 7.5
    publish(0)
    imu = sensors.imu.publish.call_args.args[0]
    assert imu.header.frame_id == "flight_base"
    assert imu.linear_acceleration.z == pytest.approx(9.81)
    assert imu.angular_velocity.y == 2.
    fix = sensors.gnss.publish.call_args.args[0]
    assert (fix.latitude, fix.longitude, fix.altitude) == (40., 116., 7.5)
    assert fix.status.status == fix.status.STATUS_FIX
    payload = json.loads(sensors.objects.publish.call_args.args[0].data)
    assert (payload["episode_id"], payload["step"], payload["sim_time_ns"]) == (42, 0, 10**9)
    bulb, socket = payload["objects"]
    assert bulb["id"] == "ceiling_bulb" and socket["id"] == "ceiling_socket"
    assert bulb["angular_velocity_radps"] == [3., 4., 5.]
    assert socket["position_m"] == [4., 2., 3.]


def test_body_specific_force_on_irregular_steps(sample):
    sensors, _, state, publish = sample
    publish(5)
    # 90 degree yaw: a world +Y acceleration is body +X.
    state[1][:, 2:] = math.sqrt(0.5)
    state[2][0, 1] = 0.008
    state[2][0, 2] = -9.81 * 0.004
    publish(6)
    force = sensors.imu.publish.call_args.args[0].linear_acceleration
    assert [force.x, force.y, force.z] == pytest.approx([2., 0., 0.], abs=1e-6)


def test_simulation_delay_disable_and_reset(sample):
    sensors, vehicle, _, publish = sample
    options = {"seed": 7, "sensor_delay_ms": 20, "imu_noise_std": 0.3, "gnss_noise_m": 2.0}
    sensors.configure(options)
    publish(1)
    sensors.configure({**options, "gnss_enabled": False})
    publish(5)
    assert not sensors.imu.publish.called
    publish(6)
    first = sensors.imu.publish.call_args.args[0]
    assert first.header.stamp.nanosec == 4_000_000
    assert first.angular_velocity_covariance[0] == pytest.approx(0.09)
    assert first.angular_velocity.x != 1.
    assert not sensors.gnss.publish.called
    assert sensors.objects.publish.call_count == 3
    sensors.reset(vehicle, options)
    publish(1)
    publish(6)
    assert sensors.imu.publish.call_count == 2
    assert sensors.imu.publish.call_args.args[0] == first
    fix = sensors.gnss.publish.call_args.args[0]
    assert fix.position_covariance[4] == 4.
    assert fix.latitude != 40.
