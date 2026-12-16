"""Freeze the pre-refactor Humble application endpoints including local QoS depths."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.ros
SNAPSHOT = Path(__file__).with_name("ros_contract.json")


@pytest.fixture
def bridge(monkeypatch):
    # In a system Python test, never mix ROS binaries from Isaac and Humble.
    monkeypatch.delenv("ISAACSIM_PATH", raising=False)
    monkeypatch.delenv("ISAACLAB_PATH", raising=False)
    pytest.importorskip("rclpy")
    from simulation.ros.bridge import RflyarmRos2Bridge
    from simulation.robot.spec import ACTIVE_JOINT_NAMES

    flight = Mock(
        max_rate_control_tilt=0.1, max_rate_horizontal_speed=0.8, max_rate_horizontal_distance=0.75
    )
    flight.state.return_value = tuple(
        torch.tensor([x])
        for x in ([0.0, 0.0, 0.0], [0.0, 0.0, 0.70710678, 0.70710678], [1.0, 2.0, 3.0], [1.0, 0.0, 0.0])
    )
    arm = Mock(joint_names=list(ACTIVE_JOINT_NAMES))
    arm.joint_state.return_value = (arm.joint_names, [0.0] * 5, [0.1] * 5, [0.0] * 5)
    gripper = Mock()
    gripper.joint_state.return_value = (["gripper"], [0.0], [0.0], [0.0])
    streams = [
        dict(camera=Mock(), topic_prefix="/" + name, frame_id=name + "_optical_frame")
        for name in ("head_camera", "hand_camera")
    ]
    # Record real message classes and the QoS passed to rclpy. Never publish to a live robot.
    node = Mock()
    with (
        patch("simulation.ros.bridge.ArmCartesianMotion"),
        patch("rclpy.ok", return_value=True),
        patch("rclpy.create_node", return_value=node),
    ):
        yield RflyarmRos2Bridge(gripper, arm, flight, camera_streams=streams)


def app_contract(bridge):
    from dataclasses import asdict
    from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, FRAMES, TOPICS

    endpoints = {}
    for mode, method in (
        ("pub", bridge.node.create_publisher),
        ("sub", bridge.node.create_subscription),
    ):
        for call in method.call_args_list:
            msg, topic, *_, qos = call.args
            key = f"{mode} {topic}"
            assert key not in endpoints
            endpoints[key] = [
                msg.__module__.split(".")[0] + "/msg/" + msg.__name__,
                qos.depth,
                qos.reliability.name,
                qos.durability.name,
                qos.history.name,
            ]
    return dict(
        endpoints=endpoints,
        topics=asdict(TOPICS),
        frames=asdict(FRAMES),
        config=asdict(DEFAULT_PUBLISH_CONFIG),
    )


def test_public_interface(bridge):
    assert app_contract(bridge) == json.loads(SNAPSHOT.read_text())


def test_state_timestamps_and_legacy_body_rates(bridge, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "bulb_removal_hover_il/src"))
    from bulb_removal_hover_il.ros_observation import build_state

    bridge.arm_motion.sample_feedback.return_value.diagnostic_message = None
    bridge.arm_motion.sample_feedback.return_value.pose.as_message_data.return_value = [0.0] * 4
    bridge._body_to_world_ee_pose = Mock()
    bridge._body_to_world_ee_pose.return_value.as_message_data.return_value = [0.0] * 4
    bridge._publish_task_state = Mock()
    camera = Mock()
    bridge.depth_camera_publishers = [camera]
    pubs = [Mock() for _ in range(4)]
    (
        bridge.drone_pose_publisher,
        bridge.drone_velocity_publisher,
        bridge.joint_state_publisher,
        bridge.arm_joint_velocity_publisher,
    ) = pubs
    for step in range(1, 5):
        bridge.publish_states(step * 4_000_000, 0.004)
    assert all(not p.publish.called for p in pubs)
    bridge.publish_states(20_000_000, 0.004)
    assert camera.update.call_count == 5
    assert all(p.publish.call_count == 1 for p in pubs)
    pose, v, joints, av = [p.publish.call_args.args[0] for p in pubs]
    assert pose.header.stamp == v.header.stamp == joints.header.stamp == av.header.stamp
    assert v.header.stamp.nanosec == 20_000_000
    assert v.header.frame_id == "map" and abs(v.twist.angular.y - 1) < 1e-6

    def state():
        return build_state(pose, joints, hover_position=(0.0, 0.0, 0.0), velocity_message=v)

    measured = state()
    np.testing.assert_allclose(measured[6:12], [1, 2, 3, 1, 0, 0], atol=1e-6)
    v.header.frame_id = "flight_base"
    v.twist.angular.x, v.twist.angular.y = 1.0, 0.0
    np.testing.assert_allclose(state(), measured, atol=1e-6)
    with pytest.raises(ValueError, match="backwards"):
        bridge.publish_states(1, 0.004)


def test_commands_do_not_interrupt_unrelated_modes(bridge):
    from sensor_msgs.msg import JointState

    bridge._joint_command_callback(JointState(name=["gripper"], position=[1.0]))
    bridge.arm_motion.cancel.assert_not_called()
    bridge.gripper.set_named_targets.assert_called_once_with(["gripper"], [pytest.approx(np.pi / 6)])
    bridge._joint_command_callback(JointState(name=["arm_joint1"], position=[0.2]))
    bridge.arm_motion.cancel.assert_called_once()
    bridge._arm_joint_velocity_callback(JointState(name=["arm_joint1"], position=[1.0]))
    bridge.arm.set_named_velocity_targets.assert_not_called()


def test_task_is_deferred_until_physics_step(bridge):
    from std_msgs.msg import String
    from geometry_msgs.msg import TwistStamped

    gate = Mock(return_value=False)
    bridge.task_interface.takeoff_enabled = gate
    bridge.task_interface.request_takeoff = Mock(return_value=True)
    bridge._task_command_callback(String(data='{"action":"takeoff"}'))
    velocity = TwistStamped()
    velocity.header.frame_id = "map"
    velocity.twist.linear.x = 0.2
    bridge._flight_velocity_callback(velocity)
    bridge.flight.set_velocity_target.assert_not_called()
    bridge.task_interface.request_takeoff.assert_not_called()
    assert bridge.process_task_commands() == 1
    bridge.task_interface.request_takeoff.assert_called_once()
    gate.return_value = True
    params = {
        "angular_max_tilt_deg": 10.0,
        "angular_max_horizontal_speed": 0.8,
        "angular_max_horizontal_distance": 0.75,
        "velocity_control_mode": "auto",
    }
    bridge.node.get_parameter.side_effect = lambda key: Mock(value=params[key])
    bridge._flight_velocity_callback(velocity)
    bridge.flight.set_velocity_target.assert_called_once_with(
        (0.2, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.0), mode="auto"
    )
    velocity.header.frame_id = "flight_base"
    bridge._flight_velocity_callback(velocity)
    assert bridge.flight.set_velocity_target.call_count == 1
