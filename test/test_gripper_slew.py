from types import SimpleNamespace

import pytest
import torch

from simulation.robot.gripper_controller import FlightGripperController
from simulation.robot.spec import GRIPPER_TARGET_SLEW_RAD_S


class _FakeRobot:
    def __init__(self):
        self.device = torch.device("cpu")
        self.num_instances = 1
        positions = torch.tensor([[0.5, -0.5, -0.5, -0.5, 0.5, 0.5]], dtype=torch.float32)
        self.data = SimpleNamespace(
            joint_pos=positions,
            joint_vel=torch.zeros_like(positions),
            applied_torque=torch.zeros_like(positions),
        )
        self.target_writes = []

    def find_joints(self, names, preserve_order=True):
        assert preserve_order
        return list(range(len(names))), list(names)

    def set_joint_position_target_index(self, target, joint_ids):
        self.target_writes.append((target.clone(), joint_ids.clone()))


def test_master_target_slews_in_both_directions():
    robot = _FakeRobot()
    controller = FlightGripperController(robot)
    controller.set_angle(-0.5)
    assert controller.goal == -0.5
    torch.testing.assert_close(controller.target, torch.full((1, 6), 0.5))
    controller.update(0.1)
    expected = 0.5 - GRIPPER_TARGET_SLEW_RAD_S * 0.1
    target, joint_ids = robot.target_writes[-1]
    torch.testing.assert_close(target, torch.tensor([[expected]]))
    assert joint_ids.tolist() == [0]
    controller.set_angle(0.5)
    controller.update(0.1)
    torch.testing.assert_close(controller.target, torch.full((1, 6), 0.5))


@pytest.mark.parametrize("dt", (0.0, -0.1, float("inf")))
def test_update_skips_invalid_timestep(dt):
    robot = _FakeRobot()
    controller = FlightGripperController(robot)
    controller.set_angle(-0.5)
    robot.target_writes.clear()
    controller.update(dt)
    assert not robot.target_writes
