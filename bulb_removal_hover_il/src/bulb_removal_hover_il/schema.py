"""The v2 hover ACT state/action and image contract."""

from __future__ import annotations

import math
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
STATE_NAMES: tuple[str, ...] = (
    "position_error_x_m",
    "position_error_y_m",
    "position_error_z_m",
    "attitude_error_x",
    "attitude_error_y",
    "attitude_error_z",
    "linear_velocity_world_x_m_s",
    "linear_velocity_world_y_m_s",
    "linear_velocity_world_z_m_s",
    "angular_velocity_body_x_rad_s",
    "angular_velocity_body_y_rad_s",
    "angular_velocity_body_z_rad_s",
    *ARM_JOINT_NAMES,
    "gripper_joint_r1_angle_rad",
)

ACTION_KEY = "action"
STATE_KEY = "observation.state"
HEAD_IMAGE_KEY = "observation.images.head"
HAND_IMAGE_KEY = "observation.images.hand"
IMAGE_KEYS: tuple[str, ...] = (HEAD_IMAGE_KEY, HAND_IMAGE_KEY)
TASK_DESCRIPTION = "rotate ceiling bulb once from free hover"
DATASET_CONTRACT = "hover_act_v2"
ROBOT_TYPE = "rflyarm_hover_v2"
# The current dataset name is part of the deployment contract.  Historical
# roots are kept read-only and must never be appended by the v2 collector.
DEFAULT_DATASET_NAME = "rflyarm_bulb_remove_hover_v2"
LEGACY_DATASET_NAMES = frozenset(
    {
        "rflyarm_bulb_remove_hover",
        "rflyarm_bulb_remove_once",
    }
)
VERSIONED_DATASET_PREFIX = "rflyarm_bulb_remove_hover_v"

DATASET_FPS = 50
CONTROL_HZ = 50
SIM_PHYSICS_HZ = 250
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640
IMAGE_CHANNELS = 3

ARM_JOINT_LIMITS_RAD: tuple[tuple[float, float], ...] = (
    (-math.pi, math.pi),
    (math.radians(-45.0), math.radians(30.0)),
    (math.radians(-45.0), math.radians(60.0)),
    (math.radians(-90.0), math.radians(90.0)),
    (math.radians(-90.0), math.radians(90.0)),
)
# PhysX position feedback can overshoot an active joint limit by a small amount
# while the drive brakes at the boundary.  Keep this tolerance narrow and clamp
# the measured value back to the physical range before exposing it to ACT.
ARM_JOINT_FEEDBACK_TOLERANCE_RAD = 5.0e-4
# Float32 representations of exact limit endpoints can differ from the Python
# float limit by a few units in the last place.  This tolerance only admits
# that representation error; labels are still rejected outside joint limits.
ARM_JOINT_ACTION_TOLERANCE_RAD = 1.0e-6
POLICY_JOINT_LIMIT_MARGIN_RAD = 1.0e-5
GRIPPER_MIN_ANGLE_RAD = -math.pi / 6.0
GRIPPER_MAX_ANGLE_RAD = math.pi / 6.0
SUCCESS_ROTATION_RAD = math.radians(30.0)


def _vector(values: Sequence[float] | np.ndarray, *, name: str, size: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def is_incompatible_dataset_name(value: str) -> bool:
    """Return whether a standard dataset name belongs outside the v2 contract."""

    name = str(value)
    if name in LEGACY_DATASET_NAMES:
        return True
    if not name.startswith(VERSIONED_DATASET_PREFIX):
        return False
    version = name.removeprefix(VERSIONED_DATASET_PREFIX)
    return version.isdigit() and name != DEFAULT_DATASET_NAME


def validate_state(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate the 18-dimensional platform-and-arm observation state."""

    state = _vector(values, name="state", size=18)
    for value, (lower, upper), name in zip(
        state[12:17], ARM_JOINT_LIMITS_RAD, ARM_JOINT_NAMES, strict=True
    ):
        if value < lower - ARM_JOINT_FEEDBACK_TOLERANCE_RAD or value > upper + ARM_JOINT_FEEDBACK_TOLERANCE_RAD:
            raise ValueError(
                f"state value for {name} is outside [{lower:.6f}, {upper:.6f}]: {value:.6f}"
            )
    state[12:17] = np.asarray(
        [
            np.clip(value, lower, upper)
            for value, (lower, upper) in zip(state[12:17], ARM_JOINT_LIMITS_RAD, strict=True)
        ],
        dtype=np.float32,
    )
    if state[17] < GRIPPER_MIN_ANGLE_RAD - 5.0e-5 or state[17] > GRIPPER_MAX_ANGLE_RAD + 5.0e-5:
        raise ValueError(f"gripper state angle is outside physical limits: {state[17]:.6f}")
    state[17] = np.clip(state[17], GRIPPER_MIN_ANGLE_RAD, GRIPPER_MAX_ANGLE_RAD)
    return state


def validate_action(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate five measured absolute joint angles and a binary gripper."""

    action = _vector(values, name="action", size=6)
    for value, (lower, upper), name in zip(
        action[:5], ARM_JOINT_LIMITS_RAD, ARM_JOINT_NAMES, strict=True
    ):
        if (
            value < lower - ARM_JOINT_ACTION_TOLERANCE_RAD
            or value > upper + ARM_JOINT_ACTION_TOLERANCE_RAD
        ):
            raise ValueError(
                f"action target for {name} is outside "
                f"[{lower:.6f}, {upper:.6f}]: {value:.6f}"
            )
    if float(action[5]) not in (-1.0, 1.0):
        raise ValueError(f"gripper action must be exactly -1 or +1, got {action[5]:.6f}")
    return action


def clip_policy_action(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Clip a model output to safe absolute-joint and binary-gripper commands."""

    action = _vector(values, name="policy action", size=6)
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


def validate_state_action_pair(
    state: Sequence[float] | np.ndarray, action: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a v2 frame and its same-frame measured-joint action label."""

    state_array = validate_state(state)
    action_array = validate_action(action)
    if not np.array_equal(action_array[:5], state_array[12:17]):
        max_error = float(np.max(np.abs(action_array[:5] - state_array[12:17])))
        raise ValueError(
            "action arm angles must exactly equal state[12:17] from the same "
            f"measured joint sample; max error={max_error:.9g} rad"
        )
    return state_array, action_array


def gripper_normalized_to_angle(normalized: float) -> float:
    value = float(normalized)
    if not math.isfinite(value) or value < -1.0 - 5.0e-5 or value > 1.0 + 5.0e-5:
        raise ValueError(f"normalized gripper feedback must be in [-1, 1], got {value}")
    value = min(max(value, -1.0), 1.0)
    return GRIPPER_MIN_ANGLE_RAD + 0.5 * (value + 1.0) * (
        GRIPPER_MAX_ANGLE_RAD - GRIPPER_MIN_ANGLE_RAD
    )


def lerobot_features(
    *, image_height: int = IMAGE_HEIGHT, image_width: int = IMAGE_WIDTH
) -> dict[str, dict[str, object]]:
    image_feature = {
        "dtype": "video",
        "shape": (int(image_height), int(image_width), IMAGE_CHANNELS),
        "names": ["height", "width", "channels"],
    }
    features: dict[str, dict[str, object]] = {
        image_key: dict(image_feature) for image_key in IMAGE_KEYS
    }
    features[STATE_KEY] = {
        "dtype": "float32",
        "shape": (18,),
        "names": list(STATE_NAMES),
    }
    features[ACTION_KEY] = {
        "dtype": "float32",
        "shape": (6,),
        "names": list(ACTION_NAMES),
    }
    return features


__all__ = [
    "ACTION_KEY",
    "ACTION_NAMES",
    "ARM_JOINT_ACTION_TOLERANCE_RAD",
    "ARM_JOINT_LIMITS_RAD",
    "ARM_JOINT_NAMES",
    "CONTROL_HZ",
    "DEFAULT_DATASET_NAME",
    "DATASET_CONTRACT",
    "DATASET_FPS",
    "GRIPPER_MAX_ANGLE_RAD",
    "GRIPPER_MIN_ANGLE_RAD",
    "HAND_IMAGE_KEY",
    "HEAD_IMAGE_KEY",
    "IMAGE_CHANNELS",
    "IMAGE_HEIGHT",
    "IMAGE_KEYS",
    "IMAGE_WIDTH",
    "LEGACY_DATASET_NAMES",
    "SIM_PHYSICS_HZ",
    "STATE_KEY",
    "STATE_NAMES",
    "SUCCESS_ROTATION_RAD",
    "TASK_DESCRIPTION",
    "ROBOT_TYPE",
    "clip_policy_action",
    "gripper_normalized_to_angle",
    "lerobot_features",
    "validate_action",
    "is_incompatible_dataset_name",
    "validate_state",
    "validate_state_action_pair",
]
