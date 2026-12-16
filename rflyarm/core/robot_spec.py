"""Static Rflyarm robot model and actuator specifications."""

from __future__ import annotations

import math


ROTOR_NAMES = [f"virtual_rotor_{index}" for index in range(1, 7)]
ROTOR_DIRECTIONS = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
MAX_ROTOR_RAD_S = 1100.0
ROTOR_CONSTANT_RAD_S = 0.00125
THRUST_CONSTANT_RPS = ROTOR_CONSTANT_RAD_S * (2.0 * math.pi) ** 2
MAX_THRUST_N = ROTOR_CONSTANT_RAD_S * MAX_ROTOR_RAD_S**2
ALLOCATION_MATRIX = (
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    (0.0, -0.4399, -0.4399, 0.0, 0.4399, 0.4399),
    (-0.508, -0.254, 0.254, 0.508, 0.254, -0.254),
    (0.02, -0.02, 0.02, -0.02, 0.02, -0.02),
)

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
# The simulator keeps the master joint in physical radians.  The public ROS
# position field for ``gripper`` is normalized to [-1, 1]: -1 is closed, +1
# is open, and every intermediate value is commandable.  Keeping the physical
# limits here makes the conversion explicit instead of hiding the calibration
# in each ROS caller.
GRIPPER_MIN_ANGLE_RAD = -math.pi / 6.0
GRIPPER_MAX_ANGLE_RAD = math.pi / 6.0
GRIPPER_NORMALIZED_MIN = -1.0
GRIPPER_NORMALIZED_MAX = 1.0
# Measured endpoint feedback can sit slightly outside the limits for two
# reasons: PhysX stores joint state in float32, and its joint limits are solved
# as constraints, so braking from the joint velocity bound overshoots for a
# single step before settling.  The overshoot was measured at 1.96e-05 rad peak
# (0.0011 deg, one step per endpoint arrival) and 1.46e-08 rad settled, and is
# identical on CPU and GPU physics.  That measurement was taken in free motion.
# Under a sustained grasp the contact reaction pushes the joint further past the
# endpoint: -0.523684 rad was observed while the jaws held the ceiling bulb,
# 8.5e-05 rad outside the limit, which aborted a deployment run mid-unscrew.
# The tolerance therefore covers the loaded case with roughly 12x margin over
# the free-motion peak while remaining 0.057 deg -- still orders of magnitude
# below any real fault such as a wrong joint index or a degree/radian mix-up.
# It is intentionally used only when converting measured feedback, never
# commands.
GRIPPER_FEEDBACK_TOLERANCE_RAD = 1.0e-3
# Rate limit for the gripper's PhysX drive target.  A raw ROS command used to
# be written straight to the drive, so the target jumped the whole 1.047 rad
# span in one physics step: the jaws reached 28-52 rad/s, the contact rang by
# ~0.48 rad (46% of full travel), and the reaction impulse tilted the fixed
# platform past its 1e-5 quaternion tolerance.  A 0.5 rad/s limit makes the full
# open-to-close stroke take about 2.1 s and leaves intermediate frames for the
# imitation policy to observe the closing motion.
GRIPPER_TARGET_SLEW_RAD_S = 0.5


def gripper_normalized_to_angle_rad(value: float) -> float:
    """Convert a public normalized gripper position to physical radians.

    Commands outside the normalized range are rejected rather than silently
    clipped, so an upstream controller cannot hide a scaling error.
    """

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
        (normalized - GRIPPER_NORMALIZED_MIN) / (GRIPPER_NORMALIZED_MAX - GRIPPER_NORMALIZED_MIN) * span
    )


def gripper_angle_rad_to_normalized(angle_rad: float) -> float:
    """Convert a measured physical gripper angle to [-1, 1].

    A tiny tolerance is allowed for float32 endpoint drift in simulator
    feedback; values inside that tolerance are clamped to the physical
    endpoint.  Command validation remains strict in
    :func:`gripper_normalized_to_angle_rad`.
    """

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
        (angle - GRIPPER_MIN_ANGLE_RAD) / span * (GRIPPER_NORMALIZED_MAX - GRIPPER_NORMALIZED_MIN)
    )
    # Bound tiny floating-point endpoint drift while preserving the strict
    # validation above.
    return min(GRIPPER_NORMALIZED_MAX, max(GRIPPER_NORMALIZED_MIN, normalized))


__all__ = [
    "GRIPPER_TARGET_SLEW_RAD_S",
    "ACTIVE_JOINT_NAMES",
    "ALLOCATION_MATRIX",
    "ARM_DRIVE_DAMPING",
    "ARM_DRIVE_STIFFNESS",
    "ARM_FOLLOWER_JOINT_NAMES",
    "ARM_TCP_OFFSET_Z_M",
    "DEFAULT_ACTIVE_JOINT_LIMITS_RAD",
    "GRIPPER_JOINT_NAMES",
    "GRIPPER_MAX_ANGLE_RAD",
    "GRIPPER_MIN_ANGLE_RAD",
    "GRIPPER_FEEDBACK_TOLERANCE_RAD",
    "GRIPPER_NORMALIZED_MAX",
    "GRIPPER_NORMALIZED_MIN",
    "GRIPPER_POSITION_SIGNS",
    "MAX_ROTOR_RAD_S",
    "MAX_THRUST_N",
    "PUBLIC_GRIPPER_NAME",
    "ROTOR_CONSTANT_RAD_S",
    "ROTOR_DIRECTIONS",
    "ROTOR_NAMES",
    "SERIAL_JOINT_NAMES",
    "THRUST_CONSTANT_RPS",
    "gripper_angle_rad_to_normalized",
    "gripper_normalized_to_angle_rad",
]
