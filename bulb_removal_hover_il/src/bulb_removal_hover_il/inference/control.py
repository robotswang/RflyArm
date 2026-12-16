"""Pure hover ACT command limits, stabilization and success criteria."""

from __future__ import annotations

import numpy as np

from ..schema import ACTION_NAMES, clip_policy_action, validate_state

HOVER_STABLE_POSITION_TOLERANCE_M = 0.01
HOVER_STABLE_ATTITUDE_TOLERANCE = 0.01
HOVER_STABLE_LINEAR_SPEED_M_S = 0.01
HOVER_STABLE_ANGULAR_SPEED_RAD_S = 0.02

# Measured over all 51,445 frames of rflyarm_bulb_remove_hover_v3: arm_joint2,
# arm_joint3, arm_joint5 and arm_joint6 are never commanded below -0.0004 rad
# (0.0000% of frames are under -0.005 rad).  The demonstration always lifts
# monotonically from zero.  The schema's kinematic limits are far wider, so a
# small negative prediction at t=0 can be executed, and the arm then settles
# into a negative band the policy has no training data for.  Deployment
# therefore floors these four joints at the demonstrated envelope.  arm_joint1
# is excluded: its data is symmetric about zero (min -0.0246, max +0.0232).
DEMONSTRATED_JOINT_FLOOR_RAD = -0.005
FLOORED_ACTION_INDICES = (1, 2, 3, 4)


def apply_demonstrated_floor(action: np.ndarray, floor_rad: float | None) -> tuple[np.ndarray, bool]:
    """Clamp single-direction joints to the demonstrated lower envelope.

    Returns the possibly-adjusted action and whether the floor engaged.  A
    ``None`` floor disables the clamp so the unmodified behaviour stays
    reachable for comparison runs.
    """

    safe = clip_policy_action(action)
    if floor_rad is None:
        return safe, False
    floor = float(floor_rad)
    if not np.isfinite(floor):
        raise ValueError("action floor must be finite")
    indices = np.asarray(FLOORED_ACTION_INDICES, dtype=int)
    engaged = bool((safe[indices] < floor).any())
    if engaged:
        safe[indices] = np.maximum(safe[indices], floor)
    return clip_policy_action(safe), engaged


def limit_joint_step(action: np.ndarray, reference: np.ndarray, max_step_rad: float) -> np.ndarray:
    """Limit active-joint targets against the newest measured feedback."""

    safe = clip_policy_action(action)
    measured = np.asarray(reference, dtype=np.float32)
    if measured.shape != (5,) or not np.isfinite(measured).all():
        raise ValueError(f"joint reference must be a finite 5-D vector, got {measured.shape}")
    max_step_rad = float(max_step_rad)
    if not np.isfinite(max_step_rad) or max_step_rad <= 0.0:
        raise ValueError("max_step_rad must be finite and positive")
    delta = np.clip(safe[:5] - measured, -max_step_rad, max_step_rad)
    safe[:5] = measured + delta
    return clip_policy_action(safe)


def build_joint_command(action: np.ndarray, joint_state_type):
    """Build one absolute-radian arm plus binary-gripper command."""

    safe = clip_policy_action(action)
    message = joint_state_type()
    message.name = list(ACTION_NAMES)
    message.position = [float(value) for value in safe]
    return message


def build_hold_command(state: np.ndarray, gripper_command: float, joint_state_type):
    """Hold measured arm joints while preserving the last gripper command."""

    return build_joint_command(
        hold_action_from_state(state, gripper_command),
        joint_state_type,
    )


def hold_action_from_state(
    state: np.ndarray,
    gripper_command: float,
) -> np.ndarray:
    """Return an absolute measured-joint hold action without ROS dependencies."""

    measured = validate_state(state)
    action = np.empty(6, dtype=np.float32)
    action[:5] = measured[12:17]
    action[5] = 1.0 if float(gripper_command) >= 0.0 else -1.0
    return clip_policy_action(action)


def platform_safety_violations(
    state: np.ndarray,
    *,
    platform_offset_m: tuple[float, ...] = (0.0, 0.0),
    max_position_error_m: float,
    max_attitude_error: float,
    max_linear_speed_m_s: float,
    max_angular_speed_rad_s: float,
) -> tuple[str, ...]:
    """Describe platform quantities outside the deployment safety envelope."""

    measured = validate_state(state)
    try:
        offset = np.asarray(platform_offset_m, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("platform_offset_m must contain two or three finite values") from error
    if offset.shape not in {(2,), (3,)} or not np.isfinite(offset).all():
        raise ValueError("platform_offset_m must contain two or three finite values")
    position_error = np.asarray(measured[0:3], dtype=np.float64).copy()
    # State[0:3] is encoded against the nominal hover reference so the policy
    # contract remains identical across v3 episodes.  Safety, however, must be
    # evaluated against the actual commanded airborne pose.
    position_error[: offset.size] += offset
    limits = (
        ("position_error", np.linalg.norm(position_error), max_position_error_m, "m"),
        ("attitude_error", np.linalg.norm(measured[3:6]), max_attitude_error, ""),
        ("linear_speed", np.linalg.norm(measured[6:9]), max_linear_speed_m_s, "m/s"),
        ("angular_speed", np.linalg.norm(measured[9:12]), max_angular_speed_rad_s, "rad/s"),
    )
    violations = []
    for name, raw_value, raw_limit, unit in limits:
        value = float(raw_value)
        limit = float(raw_limit)
        if not np.isfinite(limit) or limit <= 0.0:
            raise ValueError(f"{name} safety limit must be finite and positive")
        if value > limit:
            suffix = f" {unit}" if unit else ""
            violations.append(f"{name}={value:.5f}>{limit:.5f}{suffix}")
    return tuple(violations)


def loosened_degrees_from_baseline(
    baseline_progress_deg: float,
    current_progress_deg: float,
) -> float:
    """Return non-negative bulb loosening relative to the deployment baseline."""

    baseline = float(baseline_progress_deg)
    current = float(current_progress_deg)
    if not np.isfinite(baseline) or not np.isfinite(current):
        raise ValueError("bulb progress values must be finite")
    return max(0.0, baseline - current)


def hover_state_is_stable(
    state: np.ndarray,
    *,
    platform_offset_m: tuple[float, ...] = (0.0, 0.0),
) -> bool:
    """Return whether a platform state satisfies the hover gate.

    ``state[:3]`` is intentionally measured against the nominal policy
    reference so it remains compatible with the v3 training data.  The
    optional two/three-vector correction is applied only for the stability
    gate, without erasing the offset from the policy observation.
    """

    measured = validate_state(state)
    try:
        offset = np.asarray(platform_offset_m, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("platform_offset_m must contain two or three finite values") from error
    if offset.shape not in {(2,), (3,)} or not np.isfinite(offset).all():
        raise ValueError("platform_offset_m must contain two or three finite values")
    position_error = measured[0:3].copy()
    position_error[: offset.size] += offset
    return bool(
        np.linalg.norm(position_error) <= HOVER_STABLE_POSITION_TOLERANCE_M
        and np.linalg.norm(measured[3:6]) <= HOVER_STABLE_ATTITUDE_TOLERANCE
        and np.linalg.norm(measured[6:9]) <= HOVER_STABLE_LINEAR_SPEED_M_S
        and np.linalg.norm(measured[9:12]) <= HOVER_STABLE_ANGULAR_SPEED_RAD_S
    )


def episode_timeout_exit_code(
    first_timestamp_ns: int | None,
    current_timestamp_ns: int,
    episode_seconds: float,
) -> int:
    """Return 0 while active, or a non-zero code for an unsuccessful timeout."""

    if first_timestamp_ns is None:
        return 0
    elapsed_sim_s = (int(current_timestamp_ns) - int(first_timestamp_ns)) * 1.0e-9
    if elapsed_sim_s <= float(episode_seconds):
        return 0
    # Success is checked before this helper in the deployment loop.  Reaching
    # the duration without that threshold is therefore an explicit failure.
    return 2


def timestamp_step_count(
    previous_timestamp_ns: int,
    current_timestamp_ns: int,
    period_ns: int,
) -> int:
    """Return the number of control periods between two simulation stamps."""

    if period_ns <= 0:
        raise ValueError("period_ns must be positive")
    delta_ns = int(current_timestamp_ns) - int(previous_timestamp_ns)
    if delta_ns <= 0:
        return 0
    return max(1, int(round(delta_ns / period_ns)))
