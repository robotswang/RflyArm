"""Pure-Python contract shared by the measured recorder and dataset writer.

The module intentionally has no Isaac Lab, ROS, or LeRobot import so that the
same schema is usable in both Python runtimes.  The stored dataset contract is
kept intentionally small: continuous joint-angle state, two RGB image streams,
and a binary gripper action.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

import numpy as np

ARM_JOINT_NAMES: tuple[str, ...] = (
    "arm_joint1",
    "arm_joint2",
    "arm_joint3",
    "arm_joint5",
    "arm_joint6",
)
GRIPPER_NAME = "gripper"
ACTION_NAMES: tuple[str, ...] = (*ARM_JOINT_NAMES, GRIPPER_NAME)
STATE_NAMES: tuple[str, ...] = (*ARM_JOINT_NAMES, f"{GRIPPER_NAME}_angle_rad")

ACTION_KEY = "action"
STATE_KEY = "observation.state"
HEAD_IMAGE_KEY = "observation.images.head"
HAND_IMAGE_KEY = "observation.images.hand"
IMAGE_KEYS: tuple[str, ...] = (HEAD_IMAGE_KEY, HAND_IMAGE_KEY)
TASK_DESCRIPTION = "rotate ceiling bulb once"

DATASET_FPS = 50
CONTROL_HZ = 50
SIM_PHYSICS_HZ = 250
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640
IMAGE_CHANNELS = 3

PLATFORM_NOMINAL_XY = (0.06, -0.20)
# The platform translates while the bulb remains fixed in world coordinates.
# The asymmetric y range is intentional: a +5 mm y shift pushes the source
# rotation-start pose against arm_joint2's upper limit, whereas [-10, 0] mm
# keeps every selected corner strictly reachable.
PLATFORM_X_ABS_RANGE_M = 0.005
PLATFORM_Y_MIN_M = -0.010
PLATFORM_Y_MAX_M = 0.0
SUCCESS_ROTATION_RAD = math.radians(30.0)
PRE_ROTATION_RAD = math.radians(1.0)
EFFECTIVE_GRASP_TCP_DISTANCE_M = 0.010
EFFECTIVE_GRIPPER_CLOSED_RAD = -0.40

ARM_JOINT_LIMITS_RAD: tuple[tuple[float, float], ...] = (
    (-math.pi, math.pi),
    (math.radians(-45.0), math.radians(30.0)),
    (math.radians(-45.0), math.radians(60.0)),
    (math.radians(-90.0), math.radians(90.0)),
    (math.radians(-90.0), math.radians(90.0)),
)
GRIPPER_MIN_ANGLE_RAD = -math.pi / 6.0
GRIPPER_MAX_ANGLE_RAD = math.pi / 6.0
NORMALIZED_GRIPPER_STATE_ENV = "RFLYARM_IL_NORMALIZED_GRIPPER_STATE"
POLICY_JOINT_LIMIT_MARGIN_RAD = 1.0e-5


def _finite_vector(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (6,):
        raise ValueError(f"{name} must have shape (6,), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def validate_action(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return a validated six-dimensional policy action as float32.

    The first five components are absolute arm targets in radians.  The final
    component is the binary gripper command consumed by the RL action term:
    negative means close, non-negative means open.  We store exact endpoints
    (-1/+1) to make labels unambiguous.  The first five values are published
    unchanged through the ROS ``/joint_command`` absolute-position contract;
    no default-pose offset is applied during collection or deployment.
    """

    action = _finite_vector(values, name="action")
    for value, (lower, upper), joint_name in zip(
        action[:5], ARM_JOINT_LIMITS_RAD, ARM_JOINT_NAMES, strict=True
    ):
        if value < lower - 1.0e-6 or value > upper + 1.0e-6:
            raise ValueError(
                f"action target for {joint_name} must be in [{lower:.6f}, {upper:.6f}], got {value:.6f}"
            )
    action[5] = 1.0 if action[5] >= 0.0 else -1.0
    return action


def clip_policy_action(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Make a finite model output safe for the physical joint limits.

    Demonstration labels stay strict through :func:`validate_action`; this
    helper is only for inference, where a regression model can overshoot a
    limit by a few floating-point units.  The gripper retains the RL binary
    command semantics after clipping the five arm targets.
    """

    action = _finite_vector(values, name="policy action")
    # Keep inference commands strictly inside the simulator's double-precision
    # limits.  Casting an exact pi/2 endpoint to float32 can round just beyond
    # the Python float boundary and make an otherwise safe ROS command fail.
    lower = np.asarray(
        [limit[0] + POLICY_JOINT_LIMIT_MARGIN_RAD for limit in ARM_JOINT_LIMITS_RAD],
        dtype=np.float32,
    )
    upper = np.asarray(
        [limit[1] - POLICY_JOINT_LIMIT_MARGIN_RAD for limit in ARM_JOINT_LIMITS_RAD],
        dtype=np.float32,
    )
    action[:5] = np.clip(action[:5], lower, upper)
    action[5] = 1.0 if action[5] >= 0.0 else -1.0
    return action


def validate_state(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return a validated six-dimensional measured state as float32.

    The first five components are measured arm joint angles in radians.  The
    final component is the measured master-gripper angle in physical radians,
    not the binary command and not a normalized endpoint.  Keeping this value
    continuous lets the policy observe gripper settling and contact dynamics
    while the action label remains the unambiguous ``-1/+1`` command.
    """

    state = _finite_vector(values, name="state")
    if os.environ.get(NORMALIZED_GRIPPER_STATE_ENV) == "1":
        state[5] = gripper_normalized_to_angle(float(state[5]))
        return state
    tolerance = 1.0e-5
    if state[5] < GRIPPER_MIN_ANGLE_RAD - tolerance or state[5] > GRIPPER_MAX_ANGLE_RAD + tolerance:
        raise ValueError(
            "gripper state angle must be in physical radian range "
            f"[{GRIPPER_MIN_ANGLE_RAD:.6f}, {GRIPPER_MAX_ANGLE_RAD:.6f}], got {state[5]:.6f}"
        )
    state[5] = float(np.clip(state[5], GRIPPER_MIN_ANGLE_RAD, GRIPPER_MAX_ANGLE_RAD))
    return state


def gripper_angle_to_normalized(angle_rad: float) -> float:
    """Convert physical master-gripper feedback to the public [-1, 1] scale."""

    angle = float(angle_rad)
    if not math.isfinite(angle):
        raise ValueError("gripper angle must be finite")
    tolerance = 1.0e-5
    if angle < GRIPPER_MIN_ANGLE_RAD - tolerance or angle > GRIPPER_MAX_ANGLE_RAD + tolerance:
        raise ValueError(
            "gripper angle outside physical range "
            f"[{GRIPPER_MIN_ANGLE_RAD:.6f}, {GRIPPER_MAX_ANGLE_RAD:.6f}]: {angle:.6f}"
        )
    clipped = min(max(angle, GRIPPER_MIN_ANGLE_RAD), GRIPPER_MAX_ANGLE_RAD)
    return float(
        -1.0
        + 2.0
        * (clipped - GRIPPER_MIN_ANGLE_RAD)
        / (GRIPPER_MAX_ANGLE_RAD - GRIPPER_MIN_ANGLE_RAD)
    )


def gripper_normalized_to_angle(normalized: float) -> float:
    """Convert public continuous gripper feedback from [-1, 1] to radians."""

    value = float(normalized)
    if not math.isfinite(value):
        raise ValueError("normalized gripper state must be finite")
    tolerance = 1.0e-5
    if value < -1.0 - tolerance or value > 1.0 + tolerance:
        raise ValueError(f"normalized gripper state must be in [-1, 1], got {value:.6f}")
    clipped = min(max(value, -1.0), 1.0)
    return float(
        GRIPPER_MIN_ANGLE_RAD
        + 0.5 * (clipped + 1.0) * (GRIPPER_MAX_ANGLE_RAD - GRIPPER_MIN_ANGLE_RAD)
    )


def lerobot_features(
    *, image_height: int = IMAGE_HEIGHT, image_width: int = IMAGE_WIDTH
) -> dict[str, dict[str, object]]:
    """Return the exact LeRobot v3 feature declaration for this task."""

    if image_height <= 0 or image_width <= 0:
        raise ValueError("image dimensions must be positive")
    image_feature = {
        "dtype": "video",
        "shape": (int(image_height), int(image_width), IMAGE_CHANNELS),
        "names": ["height", "width", "channels"],
    }
    features: dict[str, dict[str, object]] = {
        image_key: dict(image_feature) for image_key in IMAGE_KEYS
    }
    features.update(
        {
            STATE_KEY: {"dtype": "float32", "shape": (6,), "names": list(STATE_NAMES)},
            ACTION_KEY: {"dtype": "float32", "shape": (6,), "names": list(ACTION_NAMES)},
        }
    )
    return features


__all__ = [
    "ACTION_KEY",
    "ACTION_NAMES",
    "ARM_JOINT_LIMITS_RAD",
    "ARM_JOINT_NAMES",
    "DATASET_FPS",
    "EFFECTIVE_GRASP_TCP_DISTANCE_M",
    "EFFECTIVE_GRIPPER_CLOSED_RAD",
    "GRIPPER_MAX_ANGLE_RAD",
    "GRIPPER_MIN_ANGLE_RAD",
    "HAND_IMAGE_KEY",
    "HEAD_IMAGE_KEY",
    "IMAGE_CHANNELS",
    "IMAGE_HEIGHT",
    "IMAGE_KEYS",
    "IMAGE_WIDTH",
    "CONTROL_HZ",
    "NORMALIZED_GRIPPER_STATE_ENV",
    "SIM_PHYSICS_HZ",
    "PLATFORM_NOMINAL_XY",
    "PLATFORM_X_ABS_RANGE_M",
    "PLATFORM_Y_MAX_M",
    "PLATFORM_Y_MIN_M",
    "PRE_ROTATION_RAD",
    "STATE_KEY",
    "STATE_NAMES",
    "SUCCESS_ROTATION_RAD",
    "TASK_DESCRIPTION",
    "clip_policy_action",
    "gripper_angle_to_normalized",
    "gripper_normalized_to_angle",
    "lerobot_features",
    "validate_action",
    "validate_state",
]
