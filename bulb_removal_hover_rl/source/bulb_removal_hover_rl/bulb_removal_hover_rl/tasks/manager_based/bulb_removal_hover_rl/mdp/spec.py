"""Local RFlyArm model constants used by the hover bulb-removal task.

The task keeps a private copy of the small set of robot constants it needs so
that installing the extension does not depend on importing the parent
``simulation`` package.  Rotor thrust is the only independent actuator input;
the reaction moment of each fixed-pitch rotor is part of the allocation
matrix.
"""

from __future__ import annotations

import math


FLIGHT_BODY_NAME = "flight_base"
ROTOR_NAMES = tuple(f"virtual_rotor_{index}" for index in range(1, 7))
ROTOR_DIRECTIONS = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)

# The USD/legacy simulator rotor model uses rad/s.  Isaac Lab Contrib's
# Thruster class receives revolutions/s, hence the explicit conversion.
MAX_ROTOR_RAD_S = 1100.0
ROTOR_CONSTANT_RAD_S = 0.00125
THRUST_CONSTANT_RPS = ROTOR_CONSTANT_RAD_S * (2.0 * math.pi) ** 2
MAX_THRUST_N = ROTOR_CONSTANT_RAD_S * MAX_ROTOR_RAD_S**2

# Maps six non-negative rotor thrusts to [T, tau_x, tau_y, tau_z].  The first
# two force rows of the legacy 6-D allocation matrix are identically zero for
# the coplanar fixed-pitch rotors, so only the four controllable rows are kept.
WRENCH_ALLOCATION_MATRIX = (
    (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    (0.0, -0.4399, -0.4399, 0.0, 0.4399, 0.4399),
    (-0.508, -0.254, 0.254, 0.508, 0.254, -0.254),
    (0.02, -0.02, 0.02, -0.02, 0.02, -0.02),
)

# Kept for diagnostics and compatibility with tools that expect a spatial
# wrench allocation matrix ordered [Fx, Fy, Fz, tau_x, tau_y, tau_z].
ALLOCATION_MATRIX = (
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    *WRENCH_ALLOCATION_MATRIX,
)

ROTOR_TAU_INCREASE_S = 0.02
ROTOR_TAU_DECREASE_S = 0.04

ACTIVE_JOINT_NAMES = (
    "arm_joint1",
    "arm_joint2",
    "arm_joint3",
    "arm_joint5",
    "arm_joint6",
)
SERIAL_JOINT_NAMES = (
    "arm_joint1",
    "arm_joint2",
    "arm_joint3",
    "arm_joint4",
    "arm_joint5",
    "arm_joint6",
)
ARM_FOLLOWER_JOINT_NAMES = (
    "arm_joint4",
    "joint_wrist1",
    "joint_wrist2",
    "joint_fore1",
    "joint_fore2",
    "joint_fore3",
)
DEFAULT_ACTIVE_JOINT_LIMITS_RAD = {
    "arm_joint1": (-math.pi, math.pi),
    "arm_joint2": (math.radians(-45.0), math.radians(30.0)),
    "arm_joint3": (math.radians(-45.0), math.radians(60.0)),
    "arm_joint5": (math.radians(-90.0), math.radians(90.0)),
    "arm_joint6": (math.radians(-90.0), math.radians(90.0)),
}
ARM_TCP_OFFSET_Z_M = 0.16
ARM_DRIVE_STIFFNESS = 4000.0
ARM_DRIVE_DAMPING = 100.0

PUBLIC_GRIPPER_NAME = "gripper"
GRIPPER_JOINT_NAMES = (
    "gripper_joint_r1",
    "gripper_joint_r2",
    "gripper_joint_r3",
    "gripper_joint_l1",
    "gripper_joint_l2",
    "gripper_joint_l3",
)
GRIPPER_POSITION_SIGNS = (1.0, -1.0, -1.0, -1.0, 1.0, 1.0)
GRIPPER_MIN_ANGLE_RAD = -math.pi / 6.0
GRIPPER_MAX_ANGLE_RAD = math.pi / 6.0
GRIPPER_NORMALIZED_MIN = -1.0
GRIPPER_NORMALIZED_MAX = 1.0
GRIPPER_FEEDBACK_TOLERANCE_RAD = 5.0e-5
GRIPPER_TARGET_SLEW_RAD_S = 5.0


def gripper_normalized_to_angle_rad(value: float) -> float:
    """Convert a public normalized gripper position to physical radians."""

    if isinstance(value, bool):
        raise ValueError("Normalized gripper position must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError("Normalized gripper position must be finite")
    if not GRIPPER_NORMALIZED_MIN <= normalized <= GRIPPER_NORMALIZED_MAX:
        raise ValueError(
            "Normalized gripper position must be in "
            f"[{GRIPPER_NORMALIZED_MIN:.1f}, {GRIPPER_NORMALIZED_MAX:.1f}], "
            f"got {normalized:.6f}"
        )
    span = GRIPPER_MAX_ANGLE_RAD - GRIPPER_MIN_ANGLE_RAD
    return GRIPPER_MIN_ANGLE_RAD + (
        (normalized - GRIPPER_NORMALIZED_MIN)
        / (GRIPPER_NORMALIZED_MAX - GRIPPER_NORMALIZED_MIN)
        * span
    )


def gripper_angle_rad_to_normalized(angle_rad: float) -> float:
    """Convert measured gripper radians to the public ``[-1, 1]`` range."""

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
    angle = min(max(angle, GRIPPER_MIN_ANGLE_RAD), GRIPPER_MAX_ANGLE_RAD)
    span = GRIPPER_MAX_ANGLE_RAD - GRIPPER_MIN_ANGLE_RAD
    normalized = GRIPPER_NORMALIZED_MIN + (
        (angle - GRIPPER_MIN_ANGLE_RAD)
        / span
        * (GRIPPER_NORMALIZED_MAX - GRIPPER_NORMALIZED_MIN)
    )
    return min(GRIPPER_NORMALIZED_MAX, max(GRIPPER_NORMALIZED_MIN, normalized))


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
