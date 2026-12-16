"""Pure helper tests for the ROS ACT deployment node.

The node was deliberately reduced to the policy's real interface: five arm
joints plus the gripper from ``/joint_states``, two colour images, one
``/joint_command`` out, and ``/task/states`` read only for ``progress_deg``.
Tests for the removed observation-side gates (fixed-platform pose, 50 Hz
period filter, consecutive-preflight counter, server-health contract) went
away with them; what is left here covers the command path, which still clips
to joint limits and rate-limits each step.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_task_state_topic_contract_uses_plural_path() -> None:
    from simulation.ros.contract import TOPICS

    assert TOPICS.task_state == "/task/states"


def _load_deployer():
    path = Path(__file__).resolve().parents[1] / "scripts" / "act_control_node.py"
    spec = importlib.util.spec_from_file_location("bulb_removal_il_act_control_node", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parser_defaults_and_no_control_mode_switch() -> None:
    module = _load_deployer()
    args = module.build_parser().parse_args(["--socket", "/tmp/act.sock"])
    assert not hasattr(args, "execute")
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(["--socket", "/tmp/act.sock", "--execute"])
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(["--socket", "/tmp/act.sock", "--dry-run"])
    assert args.fps == 50.0
    assert args.episode_seconds == pytest.approx(20.0)
    assert args.stop_after_rotation_deg == pytest.approx(30.0)
    assert args.max_joint_step_rad == pytest.approx(0.02)


def test_removed_observation_gates_are_gone() -> None:
    """The pose/period/preflight gates must not come back silently."""

    module = _load_deployer()
    for name in (
        "fixed_platform_pose_error",
        "synchronized_fixed_platform_pose_error",
        "platform_ready_for_policy",
        "observation_matches_control_period",
        "append_preflight_timestamp",
        "runtime_safety_error",
        "validate_server_health",
    ):
        assert not hasattr(module, name), f"{name} was reintroduced"
    source = (
        Path(__file__).resolve().parents[1] / "scripts" / "act_control_node.py"
    ).read_text(encoding="utf-8")
    assert "drone_pose" not in source
    assert "get_subscription_count" not in source


def test_validate_args_rejects_nonpositive_values() -> None:
    module = _load_deployer()
    for flag, value in (
        ("--fps", "0"),
        ("--episode-seconds", "0"),
        ("--max-joint-step-rad", "0"),
        ("--log-every", "0"),
    ):
        args = module.build_parser().parse_args(["--socket", "/tmp/act.sock", flag, value])
        with pytest.raises(ValueError):
            module.validate_args(args)


def test_joint_step_limit_and_command_mapping() -> None:
    module = _load_deployer()

    class FakeJointState:
        def __init__(self) -> None:
            self.name: list[str] = []
            self.position: list[float] = []

    reference = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    action = np.array([1.0, 0.4, 0.3, 0.5, 0.6, -1.0], dtype=np.float32)
    limited = module.limit_joint_step(action, reference, 0.02)
    # Every arm joint moves at most the limit; the gripper stays binary.
    assert np.all(np.abs(limited[:5] - reference[:5]) <= 0.02 + 1e-6)
    assert limited[5] == pytest.approx(-1.0)

    message = module.build_joint_command(limited, FakeJointState)
    assert len(message.name) == 6
    assert message.name[5] == "gripper"
    assert len(message.position) == 6


def test_hold_command_preserves_gripper_target() -> None:
    module = _load_deployer()

    class FakeJointState:
        def __init__(self) -> None:
            self.name: list[str] = []
            self.position: list[float] = []

    closed = module.build_hold_command(
        np.array([0.1, 0.2, 0.3, 0.4, 0.5, -0.48], dtype=np.float32), FakeJointState
    )
    assert closed.position[5] == pytest.approx(-1.0)
    assert closed.position[0] == pytest.approx(0.1, abs=1e-5)

    opened = module.build_hold_command(
        np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.52], dtype=np.float32), FakeJointState
    )
    assert opened.position[5] == pytest.approx(1.0)


def test_rotation_threshold_log_reports_steps_and_sim_time(capsys) -> None:
    module = _load_deployer()

    module.print_rotation_threshold_reached(
        loosened_deg=31.35,
        threshold_deg=30.0,
        remaining_deg=148.65,
        control_steps=379,
        elapsed_sim_s=10.2,
    )

    assert capsys.readouterr().out == (
        "[DEPLOY] rotation threshold reached: loosened 31.35/30.00 deg "
        "(remaining 148.65, control_steps=379, elapsed_sim_s=10.20)\n"
    )
