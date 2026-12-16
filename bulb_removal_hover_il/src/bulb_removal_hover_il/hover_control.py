"""Shared hover-only arm speed and deployment safety configuration.

This module intentionally has no Isaac Sim, ROS, or LeRobot dependencies so
the collection launcher, standalone hover launcher, and deployment launcher
can resolve exactly the same settings before their respective runtimes start.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
import math
import os


HOVER_ARM_COMMAND_SPEED_ENV = "RFLYARM_HOVER_ARM_MAX_SPEED_RAD_S"
HOVER_ARM_PHYSICS_SPEED_ENV = "RFLYARM_HOVER_ARM_PHYSICS_MAX_SPEED_RAD_S"
HOVER_ARM_SPEED_CANDIDATES_RAD_S = (1.0, 0.5, 0.3)
DEFAULT_HOVER_ARM_COMMAND_SPEED_RAD_S = HOVER_ARM_SPEED_CANDIDATES_RAD_S[0]
HOVER_ARM_PHYSICS_SPEED_FACTOR = 1.2
MAX_HOVER_ARM_PHYSICS_SPEED_RAD_S = 5.0
# The airborne hover scene and the v3 collection use one nominal world pose.
# Keep the accepted perturbation envelope in this dependency-free module so
# launchers and ROS nodes cannot silently drift apart.
HOVER_PLATFORM_NOMINAL_POSITION = (0.06, -0.2, 7.701665)
HOVER_PLATFORM_X_OFFSET_RANGE_M = (-0.005, 0.005)
HOVER_PLATFORM_Y_OFFSET_RANGE_M = (-0.010, 0.0)
DEFAULT_SUCCESS_ROTATION_DEG = 30.0
DEFAULT_SAFETY_POSITION_ERROR_M = 0.030
DEFAULT_SAFETY_ATTITUDE_ERROR = 0.060
DEFAULT_SAFETY_LINEAR_SPEED_M_S = 0.050
DEFAULT_SAFETY_ANGULAR_SPEED_RAD_S = 0.100
DEFAULT_SAFETY_HOLD_DURATION_S = 0.10
DEFAULT_SAFETY_ABORT_DURATION_S = 1.00
DEFAULT_SAFETY_RECOVERY_DURATION_S = 0.20


def _finite_positive(value: object, *, name: str) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite positive number") from error
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return numeric


def validate_hover_arm_command_speed(value: object) -> float:
    """Return one approved pilot speed, rejecting accidental unsafe values."""

    speed = _finite_positive(value, name="hover arm command speed")
    if not any(
        math.isclose(speed, candidate, rel_tol=0.0, abs_tol=1.0e-12)
        for candidate in HOVER_ARM_SPEED_CANDIDATES_RAD_S
    ):
        choices = ", ".join(
            str(candidate) for candidate in HOVER_ARM_SPEED_CANDIDATES_RAD_S
        )
        raise ValueError(
            "hover arm command speed must be one of the approved pilot "
            f"candidates: {choices} rad/s"
        )
    return speed


def default_hover_arm_physics_speed(command_speed_rad_s: float) -> float:
    """Match the fixed arm at full speed; keep slower pilot ceilings tight."""

    command_speed = validate_hover_arm_command_speed(command_speed_rad_s)
    if math.isclose(command_speed, 1.0, rel_tol=0.0, abs_tol=1.0e-12):
        return MAX_HOVER_ARM_PHYSICS_SPEED_RAD_S
    return command_speed * HOVER_ARM_PHYSICS_SPEED_FACTOR


@dataclass(frozen=True, slots=True)
class HoverArmSpeedConfig:
    """Resolved hover-only command and physical joint velocity limits."""

    command_speed_rad_s: float
    physics_speed_rad_s: float

    @property
    def command_step_rad_at_50_hz(self) -> float:
        return self.command_speed_rad_s / 50.0


def resolve_hover_arm_speed_config(
    *,
    command_speed_rad_s: object | None = None,
    physics_speed_rad_s: object | None = None,
    environment: Mapping[str, str] | None = None,
) -> HoverArmSpeedConfig:
    """Resolve and validate the shared hover speed contract.

    Explicit values take precedence over the environment.  The physical
    ceiling must remain above the software command cap, but may be overridden
    for a controlled pilot when that override is captured in dataset metadata.
    """

    source = os.environ if environment is None else environment
    raw_command = command_speed_rad_s
    if raw_command is None:
        raw_command = source.get(
            HOVER_ARM_COMMAND_SPEED_ENV,
            str(DEFAULT_HOVER_ARM_COMMAND_SPEED_RAD_S),
        )
    command_speed = validate_hover_arm_command_speed(raw_command)

    raw_physics = physics_speed_rad_s
    if raw_physics is None:
        raw_physics = source.get(HOVER_ARM_PHYSICS_SPEED_ENV)
    physics_speed = (
        default_hover_arm_physics_speed(command_speed)
        if raw_physics is None or not str(raw_physics).strip()
        else _finite_positive(raw_physics, name="hover arm physical speed ceiling")
    )
    if physics_speed <= command_speed:
        raise ValueError(
            "hover arm physical speed ceiling must be greater than the command "
            f"speed ({physics_speed} <= {command_speed} rad/s)"
        )
    if physics_speed > MAX_HOVER_ARM_PHYSICS_SPEED_RAD_S:
        raise ValueError(
            "hover arm physical speed ceiling exceeds the repository's proven "
            f"articulation ceiling ({physics_speed} > "
            f"{MAX_HOVER_ARM_PHYSICS_SPEED_RAD_S} rad/s)"
        )
    return HoverArmSpeedConfig(
        command_speed_rad_s=command_speed,
        physics_speed_rad_s=physics_speed,
    )


def export_hover_arm_speed_config(
    config: HoverArmSpeedConfig,
    environment: MutableMapping[str, str] | None = None,
) -> None:
    """Export a resolved config for child processes without rounding drift."""

    target = os.environ if environment is None else environment
    target[HOVER_ARM_COMMAND_SPEED_ENV] = format(config.command_speed_rad_s, ".17g")
    target[HOVER_ARM_PHYSICS_SPEED_ENV] = format(config.physics_speed_rad_s, ".17g")


def joint_step_for_rate(command_speed_rad_s: object, control_hz: object) -> float:
    """Convert a continuous joint speed cap to a per-observation command step."""

    speed = validate_hover_arm_command_speed(command_speed_rad_s)
    rate = _finite_positive(control_hz, name="control rate")
    return speed / rate


def validate_platform_offset(
    offset_x_m: object | None,
    offset_y_m: object | None,
) -> tuple[float, float]:
    """Validate one optional XY initial-platform offset in metres.

    The pair is intentionally all-or-nothing.  ``None, None`` means the
    nominal pose; a partially supplied pair is almost certainly a launch
    configuration mistake and is rejected before Isaac/ROS starts.
    """

    if offset_x_m is None and offset_y_m is None:
        return (0.0, 0.0)
    if offset_x_m is None or offset_y_m is None:
        missing = "x" if offset_x_m is None else "y"
        raise ValueError(f"platform offset x/y must be supplied together; missing {missing}")
    try:
        offset_x = float(offset_x_m)
        offset_y = float(offset_y_m)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("platform offsets must be finite numbers in metres") from error
    if not math.isfinite(offset_x) or not math.isfinite(offset_y):
        raise ValueError("platform offsets must be finite numbers in metres")
    x_min, x_max = HOVER_PLATFORM_X_OFFSET_RANGE_M
    y_min, y_max = HOVER_PLATFORM_Y_OFFSET_RANGE_M
    if not x_min <= offset_x <= x_max:
        raise ValueError(
            f"platform offset x must be in [{x_min}, {x_max}] m, got {offset_x!r}"
        )
    if not y_min <= offset_y <= y_max:
        raise ValueError(
            f"platform offset y must be in [{y_min}, {y_max}] m, got {offset_y!r}"
        )
    return (offset_x, offset_y)


def resolve_platform_offset_args(args: argparse.Namespace) -> tuple[float, float]:
    """Resolve the compact or split platform-offset options in ``args``."""

    compact = getattr(args, "platform_offset_m", None)
    split_x = getattr(args, "platform_offset_x_m", None)
    split_y = getattr(args, "platform_offset_y_m", None)
    if compact is not None and (split_x is not None or split_y is not None):
        raise ValueError(
            "use either --platform-offset-m DX DY or the split x/y options, not both"
        )
    if compact is not None:
        split_x, split_y = compact
    return validate_platform_offset(split_x, split_y)


def hover_position_with_platform_offset(
    offset_x_m: object | None,
    offset_y_m: object | None,
    *,
    nominal_position: tuple[float, float, float] = HOVER_PLATFORM_NOMINAL_POSITION,
) -> tuple[float, float, float]:
    """Return the airborne hover target after applying a validated XY offset."""

    if len(nominal_position) != 3:
        raise ValueError("nominal hover position must contain exactly three values")
    try:
        nominal = tuple(float(value) for value in nominal_position)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("nominal hover position must contain finite numbers") from error
    if not all(math.isfinite(value) for value in nominal):
        raise ValueError("nominal hover position must contain finite numbers")
    offset_x, offset_y = validate_platform_offset(offset_x_m, offset_y_m)
    return (nominal[0] + offset_x, nominal[1] + offset_y, nominal[2])


__all__ = [
    "DEFAULT_HOVER_ARM_COMMAND_SPEED_RAD_S",
    "DEFAULT_SAFETY_ABORT_DURATION_S",
    "DEFAULT_SAFETY_ANGULAR_SPEED_RAD_S",
    "DEFAULT_SAFETY_ATTITUDE_ERROR",
    "DEFAULT_SAFETY_HOLD_DURATION_S",
    "DEFAULT_SAFETY_LINEAR_SPEED_M_S",
    "DEFAULT_SAFETY_POSITION_ERROR_M",
    "DEFAULT_SAFETY_RECOVERY_DURATION_S",
    "DEFAULT_SUCCESS_ROTATION_DEG",
    "HOVER_PLATFORM_NOMINAL_POSITION",
    "HOVER_PLATFORM_X_OFFSET_RANGE_M",
    "HOVER_PLATFORM_Y_OFFSET_RANGE_M",
    "HOVER_ARM_COMMAND_SPEED_ENV",
    "HOVER_ARM_PHYSICS_SPEED_ENV",
    "HOVER_ARM_SPEED_CANDIDATES_RAD_S",
    "HoverArmSpeedConfig",
    "default_hover_arm_physics_speed",
    "export_hover_arm_speed_config",
    "joint_step_for_rate",
    "hover_position_with_platform_offset",
    "resolve_hover_arm_speed_config",
    "resolve_platform_offset_args",
    "validate_platform_offset",
    "validate_hover_arm_command_speed",
]
