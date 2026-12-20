"""Check the public scripted task without launching a simulator."""

from unittest.mock import Mock, call

import pytest


@pytest.mark.parametrize("cycles", [1, 5])
def test_fixed_sequence_only_operates_arm_and_gripper(cycles):
    pytest.importorskip("rclpy")
    from tasks.bulb_removal.demo import BulbRemovalDemo

    client = Mock()
    BulbRemovalDemo.run_sequence(client, fixed_platform=True, removal_twist_cycles=cycles)
    client._verify_fixed_platform.assert_called_once()
    client.publish_takeoff.assert_not_called()
    client.publish_drone_target.assert_not_called()
    client.publish_platform_lock.assert_not_called()
    assert client.publish_gripper.call_args_list == [call(1.0), call(-1.0)] * cycles
    assert client._move_ee.call_count == 2 + 2 * cycles
    client._stop_position_deviation_monitor.assert_called_once()


def test_flight_sequence_returns_to_one_metre_after_release():
    pytest.importorskip("rclpy")
    from tasks.bulb_removal.demo import BulbRemovalDemo

    client = Mock()
    client.task_state.bulb_state = "UNLOCKED"
    BulbRemovalDemo.run_sequence(client)
    client.publish_takeoff.assert_called_once()
    assert client.publish_platform_lock.call_args_list == [call(True), call(False)]
    assert client.publish_gripper.call_args_list == [call(1.0), call(-1.0)] * 5
    assert client.publish_drone_target.call_args_list == [
        call((0.06, -0.2, 7.74)), call((0.06, -0.2, 7.8)), call((0.0, 0.0, 1.0)),
    ]
