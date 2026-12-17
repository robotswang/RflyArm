"""Shared mechanical specs plus hover-specific motor dynamics and feedback limits."""

import math

from rflyarm.core.robot_spec import (
    ACTIVE_JOINT_NAMES,
    ALLOCATION_MATRIX,
    ARM_DRIVE_DAMPING,
    ARM_DRIVE_STIFFNESS,
    ARM_FOLLOWER_JOINT_NAMES,
    ARM_TCP_OFFSET_Z_M,
    DEFAULT_ACTIVE_JOINT_LIMITS_RAD,
    GRIPPER_JOINT_NAMES,
    GRIPPER_MAX_ANGLE_RAD,
    GRIPPER_MIN_ANGLE_RAD,
    GRIPPER_NORMALIZED_MAX,
    GRIPPER_NORMALIZED_MIN,
    GRIPPER_POSITION_SIGNS,
    MAX_ROTOR_RAD_S,
    MAX_THRUST_N,
    PUBLIC_GRIPPER_NAME,
    ROTOR_CONSTANT_RAD_S,
    ROTOR_DIRECTIONS,
    ROTOR_NAMES as _ROTOR_NAMES,
    SERIAL_JOINT_NAMES,
    THRUST_CONSTANT_RPS,
    gripper_angle_rad_to_normalized as _normalize_feedback,
    gripper_normalized_to_angle_rad,
)

FLIGHT_BODY_NAME = "flight_base"
ROTOR_NAMES = tuple(_ROTOR_NAMES)
# Keep the four controllable rows [Fz, tau_x, tau_y, tau_z].
WRENCH_ALLOCATION_MATRIX = ALLOCATION_MATRIX[2:]
ROTOR_TAU_INCREASE_S = 0.02
ROTOR_TAU_DECREASE_S = 0.04

# Retain the original PPO extension's tighter bound and faster actuator profile.
GRIPPER_FEEDBACK_TOLERANCE_RAD = 5.0e-5
GRIPPER_TARGET_SLEW_RAD_S = 5.0


def gripper_angle_rad_to_normalized(angle_rad: float) -> float:
    """Apply the hover-specific feedback tolerance before the shared conversion."""
    if isinstance(angle_rad, bool):
        raise ValueError("Gripper angle must be numeric")
    angle = float(angle_rad)
    if not math.isfinite(angle):
        raise ValueError("Gripper angle must be finite")
    tolerance = GRIPPER_FEEDBACK_TOLERANCE_RAD
    if angle < GRIPPER_MIN_ANGLE_RAD - tolerance or angle > GRIPPER_MAX_ANGLE_RAD + tolerance:
        raise ValueError(
            "Gripper angle must be in "
            f"[{GRIPPER_MIN_ANGLE_RAD:.6f}, {GRIPPER_MAX_ANGLE_RAD:.6f}] rad, "
            f"got {angle:.6f}"
        )
    return _normalize_feedback(min(max(angle, GRIPPER_MIN_ANGLE_RAD), GRIPPER_MAX_ANGLE_RAD))


__all__ = [
    "ACTIVE_JOINT_NAMES",
    "ALLOCATION_MATRIX",
    "ARM_DRIVE_DAMPING",
    "ARM_DRIVE_STIFFNESS",
    "ARM_FOLLOWER_JOINT_NAMES",
    "ARM_TCP_OFFSET_Z_M",
    "DEFAULT_ACTIVE_JOINT_LIMITS_RAD",
    "FLIGHT_BODY_NAME",
    "GRIPPER_FEEDBACK_TOLERANCE_RAD",
    "GRIPPER_JOINT_NAMES",
    "GRIPPER_MAX_ANGLE_RAD",
    "GRIPPER_MIN_ANGLE_RAD",
    "GRIPPER_NORMALIZED_MAX",
    "GRIPPER_NORMALIZED_MIN",
    "GRIPPER_POSITION_SIGNS",
    "GRIPPER_TARGET_SLEW_RAD_S",
    "MAX_ROTOR_RAD_S",
    "MAX_THRUST_N",
    "PUBLIC_GRIPPER_NAME",
    "ROTOR_CONSTANT_RAD_S",
    "ROTOR_DIRECTIONS",
    "ROTOR_NAMES",
    "ROTOR_TAU_DECREASE_S",
    "ROTOR_TAU_INCREASE_S",
    "SERIAL_JOINT_NAMES",
    "THRUST_CONSTANT_RPS",
    "WRENCH_ALLOCATION_MATRIX",
    "gripper_angle_rad_to_normalized",
    "gripper_normalized_to_angle_rad",
]
