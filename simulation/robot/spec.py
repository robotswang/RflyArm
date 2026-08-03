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
GRIPPER_CLOSED_COMMAND = 0.0
GRIPPER_OPEN_COMMAND = 1.0
GRIPPER_JOINT_NAMES = (
    "gripper_joint_r1",
    "gripper_joint_r2",
    "gripper_joint_r3",
    "gripper_joint_l1",
    "gripper_joint_l2",
    "gripper_joint_l3",
)
GRIPPER_POSITION_SIGNS = (1.0, -1.0, -1.0, -1.0, 1.0, 1.0)
GRIPPER_MIN_COMMAND = 0.0
GRIPPER_MAX_COMMAND = 1.0
GRIPPER_ANGLE_OFFSET_RAD = -0.5
GRIPPER_ANGLE_SCALE_RAD = 1.0


__all__ = [
    "ACTIVE_JOINT_NAMES",
    "ALLOCATION_MATRIX",
    "ARM_DRIVE_DAMPING",
    "ARM_DRIVE_STIFFNESS",
    "ARM_FOLLOWER_JOINT_NAMES",
    "ARM_TCP_OFFSET_Z_M",
    "DEFAULT_ACTIVE_JOINT_LIMITS_RAD",
    "GRIPPER_ANGLE_OFFSET_RAD",
    "GRIPPER_ANGLE_SCALE_RAD",
    "GRIPPER_CLOSED_COMMAND",
    "GRIPPER_JOINT_NAMES",
    "GRIPPER_MAX_COMMAND",
    "GRIPPER_MIN_COMMAND",
    "GRIPPER_OPEN_COMMAND",
    "GRIPPER_POSITION_SIGNS",
    "MAX_ROTOR_RAD_S",
    "MAX_THRUST_N",
    "PUBLIC_GRIPPER_NAME",
    "ROTOR_CONSTANT_RAD_S",
    "ROTOR_DIRECTIONS",
    "ROTOR_NAMES",
    "SERIAL_JOINT_NAMES",
    "THRUST_CONSTANT_RPS",
]
