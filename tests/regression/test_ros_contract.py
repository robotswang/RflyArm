"""Check ROS 2 application endpoints including local QoS depths."""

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
    # Use only the ROS bindings selected by the test launcher.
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


def test_normal_feedback_uses_latest_sample_on_both_ends(bridge):
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy

    from simulation.ros.task_client import RflyarmTaskClient

    with (
        patch.object(Node, "__init__", return_value=None),
        patch.object(Node, "create_subscription") as subscribe,
        patch.object(Node, "create_publisher") as publish,
    ):
        RflyarmTaskClient("depth_check")

    feedback = {c.args[1]: c.args[3] for c in subscribe.call_args_list}
    assert set(feedback) == {
        "/clock", "/drone/pose", "/drone/velocity", "/joint_states",
        "/arm/ee_pos", "/arm/ee_pos_world", "/task/states",
    }
    for qos in [*feedback.values(), *(c.args[2] for c in bridge.node.create_publisher.call_args_list)]:
        assert qos.history == HistoryPolicy.KEEP_LAST
        assert qos.depth == 1
    commands = {c.args[1]: c.args[2] for c in publish.call_args_list}
    inputs = {c.args[1]: c.args[3] for c in bridge.node.create_subscription.call_args_list}
    assert set(commands) == {
        "/drone/cmd_pose", "/arm/cmd_ee_pos", "/joint_command",
        "/gripper/cmd_position", "/task/command",
    }
    assert set(inputs) == set(commands) | {"/drone/cmd_vel", "/arm/cmd_joint_vel"}
    for topic, qos in inputs.items():
        assert qos.history == HistoryPolicy.KEEP_LAST
        assert qos.depth == (10 if topic == "/task/command" else 1)
        if topic in commands:
            assert commands[topic] == qos


def test_gripper_has_independent_queue_and_combined_targets_stay_atomic(bridge):
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64
    from simulation.ros.task_client import RflyarmTaskClient

    pubs = {}

    def publisher(_msg, topic, _qos):
        pubs[topic] = Mock()
        return pubs[topic]

    with (
        patch.object(Node, "__init__", return_value=None),
        patch.object(Node, "create_subscription"),
        patch.object(Node, "create_publisher", side_effect=publisher),
    ):
        client = RflyarmTaskClient("gripper_check")

    client.joint_sequence = 11
    assert client.publish_joint_targets({"arm_joint1": 0.15}) == 11
    assert client.publish_gripper(-1.0) == 11
    joint = pubs["/joint_command"].publish
    grip = pubs["/gripper/cmd_position"].publish
    joint.assert_called_once_with(JointState(name=["arm_joint1"], position=[0.15]))
    grip.assert_called_once_with(Float64(data=-1.0))
    bridge._gripper_command_callback(grip.call_args.args[0])
    bridge.arm_motion.cancel.assert_not_called()
    bridge.arm.set_named_targets.assert_not_called()
    bridge.gripper.set_named_targets.assert_called_once_with(["gripper"], [pytest.approx(-np.pi / 6)])
    client.publish_joint_targets({"gripper": 1.0})
    grip.assert_called_with(Float64(data=1.0))
    assert joint.call_count == 1
    client.publish_joint_targets({"arm_joint1": 0.2, "gripper": -1.0})
    both = joint.call_args.args[0]
    assert both == JointState(name=["arm_joint1", "gripper"], position=[0.2, -1.0])
    assert grip.call_count == 2
    bridge._joint_command_callback(both)
    bridge.arm.set_named_targets.assert_called_once_with(["arm_joint1"], [0.2])
    bridge.arm_motion.cancel.assert_called_once()
    assert bridge.gripper.set_named_targets.call_count == 2
    for invalid in (1.1, -2.0, float("nan")):
        with pytest.raises(ValueError):
            client.publish_gripper(invalid)
        bridge._gripper_command_callback(Float64(data=invalid))
    assert grip.call_count == 2
    assert bridge.gripper.set_named_targets.call_count == 2


def test_state_timestamps_and_map_frame_rates(bridge):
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
    assert v.header.frame_id == "map"
    # The fixture has a 90-degree yaw, so body X maps to world Y.
    linear, angular = v.twist.linear, v.twist.angular
    assert (linear.x, linear.y, linear.z) == pytest.approx((1, 2, 3))
    assert (angular.x, angular.y, angular.z) == pytest.approx((0, 1, 0), abs=1e-6)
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


@pytest.mark.parametrize("gui", [True, False])
def test_paused_management_keeps_ros_alive_without_advancing_physics(bridge, gui):
    from std_msgs.msg import String

    from simulation.engine.loop import run_loop
    from simulation.ros import management

    app, sim, scene, vehicle = Mock(), Mock(has_gui=gui), Mock(), Mock()
    sim.get_physics_dt.return_value = 0.004
    app.is_running.side_effect = [True, True, False]
    with (
        patch.object(management, "SceneReset"),
        patch.object(management, "SimSensors"),
        patch.object(management, "ContactSensing"),
        patch.object(management, "WrenchControl"),
    ):
        manager = management.SimulationManager(
            bridge, sim, scene, vehicle, Mock(airborne=False, initial_pose=None),
            Mock(), Mock(), Mock(), Mock(),
        )
    commands = {
        call.args[1]: call.args[2] for call in bridge.node.create_subscription.call_args_list
    }
    commands["/sim/command"](String(data='{"action":"pause"}'))
    with patch.object(bridge, "process_commands") as spin:
        run_loop(
            app, sim, scene, dt=0.004, vehicle=vehicle, ros=bridge,
            cameras=Mock(), markers=Mock(), rotors=Mock(), manager=manager,
        )
    assert spin.call_count == 2
    sim.step.assert_not_called()
    assert sim.render.called is gui
    vehicle.update.assert_not_called()
    assert manager.control.sim_time_ns == 0
    commands["/sim/command"](String(data='{"action":"resume"}'))
    assert manager.advance_requested()
