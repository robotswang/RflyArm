from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_hover_act_node.py"
SPEC = importlib.util.spec_from_file_location("hover_act_node_under_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
NODE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NODE)

DEPLOYMENT_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "run_hover_act_deployment.py"
)
DEPLOYMENT_SPEC = importlib.util.spec_from_file_location(
    "hover_act_deployment_under_test",
    DEPLOYMENT_SCRIPT,
)
assert DEPLOYMENT_SPEC is not None and DEPLOYMENT_SPEC.loader is not None
DEPLOYMENT = importlib.util.module_from_spec(DEPLOYMENT_SPEC)
DEPLOYMENT_SPEC.loader.exec_module(DEPLOYMENT)


def valid_state() -> np.ndarray:
    state = np.zeros(18, dtype=np.float32)
    state[17] = 0.5
    return state


def test_deployment_step_defaults_to_speed_over_rate() -> None:
    args = NODE.build_parser().parse_args(
        ["--socket", "/tmp/hover-act-test.sock", "--arm-speed-rad-s", "0.3"]
    )
    NODE.validate_args(args)
    assert args.max_joint_step_rad == pytest.approx(0.006)


def test_launcher_recommends_ten_execute_steps() -> None:
    args = DEPLOYMENT.build_parser().parse_args(["--checkpoint", "/tmp/checkpoint"])
    assert args.execute_steps == 10
    assert args.arm_speed_rad_s == 1.0
    assert args.max_joint_step_rad is None


def test_platform_offset_is_forwarded_to_hover_node() -> None:
    args = DEPLOYMENT.build_parser().parse_args(
        [
            "--checkpoint",
            "/tmp/checkpoint",
            "--platform-offset-m",
            "0.004",
            "-0.008",
        ]
    )
    command = DEPLOYMENT.build_ros_command(args)
    shell = command[-1]
    assert "--platform-offset-x-m 0.004" in shell
    assert "--platform-offset-y-m -0.008" in shell


def test_platform_offset_updates_hover_only_initial_pose() -> None:
    args = importlib.util.spec_from_file_location(
        "hover_only_under_test",
        Path(__file__).resolve().parents[1] / "scripts" / "run_hover_only.py",
    )
    assert args is not None and args.loader is not None
    hover_only = importlib.util.module_from_spec(args)
    args.loader.exec_module(hover_only)
    parsed = hover_only.build_parser().parse_args(
        ["--platform-offset-x-m", "0.004", "--platform-offset-y-m", "-0.008"]
    )
    offset = hover_only.resolve_platform_offset(parsed)
    pose = json.loads(hover_only.initial_airborne_pose(*offset))
    assert pose["position"]["x"] == pytest.approx(0.064)
    assert pose["position"]["y"] == pytest.approx(-0.208)
    assert pose["position"]["z"] == pytest.approx(7.701665)


def test_platform_offset_stability_gate_uses_actual_hover_target() -> None:
    state = valid_state()
    # State position error is nominal-reference minus measured pose.  A pose
    # at (+4 mm, -8 mm) therefore appears as (-4 mm, +8 mm) in the policy
    # state, but should be stable relative to its offset hover target.
    state[:3] = np.asarray((-0.004, 0.008, 0.0), dtype=np.float32)
    assert NODE.hover_state_is_stable(state, platform_offset_m=(0.004, -0.008))


def test_episode_timeout_is_failure_exit_code() -> None:
    assert NODE.episode_timeout_exit_code(None, 2_000_000_000, 1.0) == 0
    assert NODE.episode_timeout_exit_code(0, 1_000_000_000, 1.0) == 0
    assert NODE.episode_timeout_exit_code(0, 1_000_000_001, 1.0) == 2


def test_hold_uses_measured_joints_and_preserves_closed_gripper() -> None:
    state = valid_state()
    state[12:17] = np.asarray((0.1, -0.2, 0.3, -0.4, 0.5), dtype=np.float32)
    action = NODE.hold_action_from_state(state, -1.0)
    np.testing.assert_allclose(action[:5], state[12:17])
    assert action[5] == -1.0


def test_platform_safety_reports_exceeded_velocity() -> None:
    state = valid_state()
    state[6] = 0.051
    violations = NODE.platform_safety_violations(
        state,
        max_position_error_m=0.03,
        max_attitude_error=0.06,
        max_linear_speed_m_s=0.05,
        max_angular_speed_rad_s=0.10,
    )
    assert len(violations) == 1
    assert violations[0].startswith("linear_speed=")


def test_success_is_relative_to_baseline() -> None:
    assert NODE.loosened_degrees_from_baseline(176.0, 145.5) == pytest.approx(30.5)
    assert NODE.loosened_degrees_from_baseline(176.0, 177.0) == 0.0
