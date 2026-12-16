"""Exercise the arm's velocity stream without loading PhysX."""

from unittest.mock import Mock

import pytest
import torch

from rflyarm.core.robot_spec import ACTIVE_JOINT_NAMES
from simulation.robot.arm_velocity import ArmVelocityControl


def test_named_velocity_and_watchdog(monkeypatch):
    arm = ArmVelocityControl()
    arm.device = "cpu"
    arm.joint_names = ACTIVE_JOINT_NAMES
    arm.robot = Mock()
    arm.control_mode = "velocity"
    arm.joint_ids = list(range(5))
    for name in ("velocity_reference", "velocity_target", "commanded", "target"):
        setattr(arm, name, torch.zeros((1, 5)))
    arm.velocity_joint_limits = torch.tensor([[-1.0, 1.0]] * 5)
    arm.max_joint_velocity_rad_s = 0.2
    arm.max_joint_acceleration_rad_s2 = 0.2
    arm.velocity_limit_margin_rad = 0.002
    arm.velocity_command_timeout_s = 0.5
    arm.positions = lambda: arm.commanded
    monkeypatch.setattr("simulation.robot.arm_velocity.time.monotonic", lambda: 1.0)
    arm.set_named_velocity_targets(list(reversed(arm.joint_names)), [1.0, 0.0, 0.0, 0.0, 0.0])
    assert arm.velocity_target.tolist()[0] == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.2])
    with pytest.raises(ValueError):
        arm.set_named_velocity_targets([arm.joint_names[0]] * 5, [0.0] * 5)
    assert arm._velocity_received_at == 1.0
    arm._update_velocity(0.1)
    assert arm.commanded[0, 4].item() == pytest.approx(0.002)
    monkeypatch.setattr("simulation.robot.arm_velocity.time.monotonic", lambda: 1.5)
    arm._update_velocity(0.1)
    assert arm.control_mode == "position"
    assert torch.count_nonzero(arm.velocity_reference) == 0
