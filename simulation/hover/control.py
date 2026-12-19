"""Hover settings that can be validated before starting Isaac Lab."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os


HOVER_ARM_COMMAND_SPEED_ENV = "RFLYARM_HOVER_ARM_MAX_SPEED_RAD_S"
HOVER_ARM_PHYSICS_SPEED_ENV = "RFLYARM_HOVER_ARM_PHYSICS_MAX_SPEED_RAD_S"
INITIAL_AIRBORNE_POSE_ENV = "RFLYARM_INITIAL_AIRBORNE_POSE"
HOVER_ARM_SPEED_CANDIDATES_RAD_S = (1.0, 0.5, 0.3)
MAX_HOVER_ARM_PHYSICS_SPEED_RAD_S = 5.0
HOVER_PLATFORM_NOMINAL_POSITION = (0.06, -0.2, 7.701665)
HOVER_PLATFORM_X_OFFSET_RANGE_M = (-0.005, 0.005)
HOVER_PLATFORM_Y_OFFSET_RANGE_M = (-0.010, 0.0)


@dataclass(frozen=True, slots=True)
class HoverArmSpeedConfig:
    command_speed_rad_s: float
    physics_speed_rad_s: float


def resolve_hover_arm_speed_config(
    *, command_speed_rad_s=None, physics_speed_rad_s=None, environment=None
) -> HoverArmSpeedConfig:
    """Explicit limits override the inherited values at each launch."""
    source = os.environ if environment is None else environment
    if command_speed_rad_s is None:
        command_speed_rad_s = source.get(HOVER_ARM_COMMAND_SPEED_ENV, "1.0")
    command = float(command_speed_rad_s)
    if not any(
        math.isclose(command, value, rel_tol=0.0, abs_tol=1.0e-12)
        for value in HOVER_ARM_SPEED_CANDIDATES_RAD_S
    ):
        raise ValueError(f"hover arm speed must be one of {HOVER_ARM_SPEED_CANDIDATES_RAD_S} rad/s")

    if physics_speed_rad_s is None:
        physics_speed_rad_s = source.get(HOVER_ARM_PHYSICS_SPEED_ENV)
    if physics_speed_rad_s is None or not str(physics_speed_rad_s).strip():
        # Keep the full articulation ceiling at nominal speed.
        full_speed = math.isclose(command, 1.0, rel_tol=0.0, abs_tol=1.0e-12)
        physics = MAX_HOVER_ARM_PHYSICS_SPEED_RAD_S if full_speed else 1.2 * command
    else:
        physics = float(physics_speed_rad_s)
    if not command < physics <= MAX_HOVER_ARM_PHYSICS_SPEED_RAD_S:
        raise ValueError(
            f"hover arm physical ceiling must be greater than {command} and "
            f"at most {MAX_HOVER_ARM_PHYSICS_SPEED_RAD_S} rad/s"
        )
    return HoverArmSpeedConfig(command, physics)


def validate_platform_offset(dx, dy) -> tuple[float, float]:
    if dx is None and dy is None:
        return 0.0, 0.0
    if dx is None or dy is None:
        raise ValueError("platform offsets x and y must be supplied together")
    x, y = float(dx), float(dy)
    for axis, value, (lower, upper) in (
        ("x", x, HOVER_PLATFORM_X_OFFSET_RANGE_M),
        ("y", y, HOVER_PLATFORM_Y_OFFSET_RANGE_M),
    ):
        if not lower <= value <= upper:
            raise ValueError(f"platform offset {axis} must be in [{lower}, {upper}] m")
    return x, y


def initial_airborne_pose(dx: float, dy: float) -> str:
    """Encode the validated offset as a world pose for the simulator process."""
    x, y, z = HOVER_PLATFORM_NOMINAL_POSITION
    return json.dumps(
        {
            "position": {"x": x + dx, "y": y + dy, "z": z},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
        separators=(",", ":"),
    )


def read_airborne_pose(environment=None) -> tuple[float, ...] | None:
    """Decode an optional world pose and normalize the orientation in xyzw order."""
    source = os.environ if environment is None else environment
    raw = source.get(INITIAL_AIRBORNE_POSE_ENV, "")
    if not raw.strip():
        return None
    try:
        pose = json.loads(raw)
        position = tuple(float(pose["position"][name]) for name in "xyz")
        orientation = tuple(float(pose["orientation"][name]) for name in "xyzw")
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{INITIAL_AIRBORNE_POSE_ENV} requires JSON position and orientation") from error
    norm = math.hypot(*orientation)
    if not all(map(math.isfinite, (*position, norm))) or norm < 1.0e-8:
        raise ValueError(f"{INITIAL_AIRBORNE_POSE_ENV} requires a finite pose and nonzero quaternion")
    return (*position, *(value / norm for value in orientation))
