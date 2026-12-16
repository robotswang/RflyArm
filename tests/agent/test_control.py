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
    "topic", [TOPICS.drone_command_pose, TOPICS.arm_command_joint_velocity, TOPICS.clock]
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
