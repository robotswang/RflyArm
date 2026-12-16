"""Deterministic agent checks without any DDS traffic or simulation process."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.ros
pytest.importorskip("rclpy")

from rflyarm.agent import control
from simulation.ros.contract import ROS_NODE_NAME, TOPICS


@pytest.fixture()
def controller():
    # Avoid opening the graph and advance simulation time on each cancel.wait().
    c = object.__new__(control.Controller)
    c._running = threading.Lock()
    c._stop = threading.Event()
    c._gate = threading.RLock()
    c._connected = True
    c._fault = ""
    c._last_wall = time.monotonic()
    c._state = dict(
        control._EMPTY,
        sim_time_s=0,
        position=[0, 0, 0.345],
        velocity=[0, 0, 0],
        mode="position",
        locked=True,
        gripper=1.0,
        gripper_speed_rad_s=0.0,
    )
    agent = SimpleNamespace(node_name="rflyarm_agent", node_namespace="/")
    sim = SimpleNamespace(node_name=ROS_NODE_NAME, node_namespace="/")
    c._node = Mock()
    c._node.get_name.return_value = agent.node_name
    c._node.get_subscriptions_info_by_topic.return_value = [sim]
    c._node.get_publishers_info_by_topic.side_effect = lambda t: (
        [sim] if t in control._FEEDBACK else [agent] if t in control._PUBLISHED else []
    )
    return c


@pytest.mark.parametrize("domain, local", [("", "1"), ("0", "1"), ("77", "0")])
def test_domain_must_be_private(monkeypatch, domain, local):
    monkeypatch.setenv("ROS_DOMAIN_ID", domain)
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", local)
    with pytest.raises(RuntimeError, match="独立"):
        control.Controller()


@pytest.mark.parametrize(
    "topic", [
        TOPICS.drone_command_pose, TOPICS.gripper_command,
        TOPICS.drone_command_velocity, TOPICS.arm_command_joint_velocity, TOPICS.clock,
    ]
)
def test_other_writer_blocks_commands(controller, topic):
    node = controller._node
    original = node.get_publishers_info_by_topic.side_effect
    node.get_publishers_info_by_topic.side_effect = lambda t: (
        original(t) + ([Mock()] if t == topic else [])
    )
    with pytest.raises(RuntimeError, match="冲突"):
        controller.execute([dict(action="takeoff")], threading.Event(), Mock())
    node.publish_takeoff.assert_not_called()


def test_stale_feedback_and_invalid_steps_do_not_publish(controller):
    node = controller._node
    with pytest.raises(RuntimeError, match="第 2 步"):
        controller.execute(
            [dict(action="takeoff"), dict(action="reset")], threading.Event(), Mock()
        )
    controller._last_wall -= control._STALE_S + 1
    assert not controller.snapshot()["ready"]
    with pytest.raises(RuntimeError, match="超时"):
        controller.execute([dict(action="takeoff")], threading.Event(), Mock())
    node.publish_takeoff.assert_not_called()


def test_new_stable_feedback_required_and_metrics_use_measurements(controller):
    # First sample is at the target but too fast. A subsequent short drift resets settling.
    samples = iter(
        [
            (0.1, dict(active=True, locked=False, position=[0, 0, 1], velocity=[0, 0, 0.35])),
            (0.2, dict(velocity=[0, 0, 0])),
            (0.3, dict(position=[0, 0, 1.1])),
            (0.5, dict(position=[0, 0, 1])),
            (0.8, {}),
            (0.9, dict(position=[0, 0, 1.2])),
            (1.2, {}),
            (1.4, {}),
            (1.5, dict(gripper=-1.0, gripper_speed_rad_s=-0.25)),
            (1.9, dict(gripper_speed_rad_s=0.0)),
            (2.3, {}),
        ]
    )

    def advance(_timeout):
        stamp, sample = next(samples)
        controller._state = dict(controller._state, sim_time_s=stamp, **sample)

    cancel = threading.Event()
    cancel.wait = advance
    result = controller.execute(
        [
            dict(action="takeoff"),
            dict(action="move_to", x=0, y=0, z=1.2),
            dict(action="hold", seconds=0.1),
            dict(action="gripper", value=-1),
        ],
        cancel,
        Mock(),
    )
    assert result == dict(
        steps=4,
        initial_position=[0, 0, 0.345],
        plan=[
            dict(action="takeoff"),
            dict(action="move_to", x=0, y=0, z=1.2),
            dict(action="hold", seconds=0.1),
            dict(action="gripper", value=-1),
        ],
        duration_s=2.3,
        max_altitude_m=1.2,
        max_speed_mps=0.35,
        final_position=[0, 0, 1.2],
        final_gripper=-1.0,
    )
    controller._node.publish_takeoff.assert_called_once_with()
    controller._node.publish_drone_target.assert_called_once_with((0, 0, 1.2))
    controller._node.publish_gripper.assert_called_once_with(-1)


@pytest.mark.parametrize("cancel_now, error", [(True, "已停止"), (False, "超时")])
def test_interruption_stops_subsequent_steps(controller, cancel_now, error):
    cancel = threading.Event()

    def interrupt(_timeout):
        if cancel_now:
            cancel.set()
        else:
            controller._state = dict(controller._state, sim_time_s=25.0)

    cancel.wait = interrupt
    with pytest.raises(RuntimeError, match=error):
        controller.execute(
            [dict(action="takeoff"), dict(action="gripper", value=-1)], cancel, Mock()
        )
    controller._node.publish_gripper.assert_not_called()
    assert not controller._running.locked()


@pytest.mark.parametrize("mode", ["position", "velocity"])
def test_project_stop_brakes_until_fresh_stable_position_feedback(controller, mode):
    controller.set_project_control(True)
    controller._state.update(active=True, locked=False, position=[0.1, 0, 1],
                             velocity=[0.3, 0, 0], mode=mode)
    samples = iter([
        (0.1, "braking", 0.04), (0.3, "braking", 0.01),
        (0.4, "position", 0.03), (0.5, "position", 0.10),
        (0.6, "position", 0.01), (0.7, "position", 0.01), (0.9, "position", 0.01),
    ])
    shutdown = threading.Event()

    def advance(_timeout):
        assert controller._running.locked() and controller._node.publish_brake.called
        stamp, current_mode, speed = next(samples)
        controller._state.update(sim_time_s=stamp, mode=current_mode, velocity=[speed, 0, 0])

    shutdown.wait = advance
    controller.brake_project(shutdown, Mock())
    assert controller._state["sim_time_s"] == 0.9
    assert controller._project and controller._running.locked()
    controller.set_project_control(False)
    assert not controller._running.locked()


def test_project_brake_starts_without_waiting_for_process_exit(controller):
    controller.set_project_control(True)
    controller.request_project_brake()
    controller._node.publish_brake.assert_not_called()
    controller._state.update(active=True, locked=False)
    controller.request_project_brake()
    controller._node.publish_brake.assert_called_once_with()
    controller.set_project_control(False)
    controller.request_project_brake()
    controller._node.publish_brake.assert_called_once_with()


def test_brake_timeout_does_not_report_hover(controller, monkeypatch):
    controller.set_project_control(True)
    controller._state.update(active=True, locked=False, mode="velocity")
    ticks = iter([0, 31])
    monkeypatch.setattr(control, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    with pytest.raises(RuntimeError, match="未能确认"):
        controller.brake_project(threading.Event(), Mock())


def test_project_stop_does_not_move_a_locked_or_stopped_platform(controller):
    controller.set_project_control(True)
    shutdown = threading.Event()
    controller.brake_project(shutdown, Mock())
    controller._state.update(active=True, locked=False)
    shutdown.set()
    controller.brake_project(shutdown, Mock())
    controller._node.publish_brake.assert_not_called()


def test_project_stop_requires_live_feedback_and_unique_bridge(controller):
    controller.set_project_control(True)
    controller._state.update(active=True, locked=False)
    controller._node.get_subscriptions_info_by_topic.return_value = []
    with pytest.raises(RuntimeError, match="控制端点"):
        controller.brake_project(threading.Event(), Mock())
    controller._last_wall -= control._STALE_S + 1
    with pytest.raises(RuntimeError, match="超时"):
        controller.brake_project(threading.Event(), Mock())
    controller._node.publish_brake.assert_not_called()


def test_brake_publishes_zero_velocity_in_world_frame():
    node = Mock()
    control._Client.publish_brake(node)
    msg, = node._brake.publish.call_args.args
    assert msg.header.frame_id == control.FRAMES.map
    for vector in (msg.twist.linear, msg.twist.angular):
        assert (vector.x, vector.y, vector.z) == (0, 0, 0)


def test_ground_wait_and_hover_require_different_feedback(controller):
    ground = controller._state
    flight = dict(ground, active=True, locked=False)
    assert control._settled(dict(action="wait"), ground, ground)
    assert control._settled(dict(action="hold"), flight, flight)
    for altered in (ground, dict(flight, locked=True), dict(flight, mode="velocity")):
        with pytest.raises(RuntimeError, match="空中悬停"):
            control._settled(dict(action="hold"), altered, flight)
    with pytest.raises(RuntimeError, match="地面等待"):
        control._settled(dict(action="wait"), flight, ground)
