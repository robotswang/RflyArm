"""Monotonic synchronized trajectories for arm and Cartesian EE commands."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# For s(u) = 10u^3 - 15u^4 + 6u^5 on u in [0, 1].
_MAX_QUINTIC_SLOPE = 1.875
_MAX_QUINTIC_CURVATURE = 10.0 / math.sqrt(3.0)

# The bulb stroke spans 0.64 rad.  These limits keep its synchronized quintic
# reference below two seconds (1.846 s nominal).  The globally increased arm
# drive response in ``world/scene_config.py`` keeps the physical joints close
# to that fast reference; otherwise unequal joint lag becomes TCP translation.
DEFAULT_CARTESIAN_MAX_LINEAR_VELOCITY_M_S = 0.12
DEFAULT_CARTESIAN_MAX_LINEAR_ACCELERATION_M_S2 = 0.50
DEFAULT_CARTESIAN_MAX_ANGULAR_VELOCITY_RAD_S = 0.65
DEFAULT_CARTESIAN_MAX_ANGULAR_ACCELERATION_RAD_S2 = 1.20
_REPEATED_CARTESIAN_POSITION_TOLERANCE_M = 1.0e-9
DEFAULT_ARM_COMMAND_SPEED_RAD_S = 1.0


@dataclass(frozen=True, slots=True)
class CartesianTrajectoryLimits:
    """SI-unit Cartesian limits derived from a joint command speed cap."""

    max_linear_velocity_m_s: float
    max_linear_acceleration_m_s2: float
    max_angular_velocity_rad_s: float
    max_angular_acceleration_rad_s2: float
    time_scale: float


def cartesian_limits_for_arm_speed(
    max_arm_speed_rad_s: float,
) -> CartesianTrajectoryLimits:
    """Scale Cartesian velocity and acceleration with the arm speed.

    Velocity scales linearly and acceleration quadratically.  This preserves
    the shape of a quintic trajectory under a uniform time dilation: halving
    the hover arm speed doubles the planned duration without retaining the
    original high acceleration.  Speeds above the repository default do not
    raise the proven Cartesian limits.
    """

    speed = float(max_arm_speed_rad_s)
    if not math.isfinite(speed) or speed <= 0.0:
        raise ValueError("max_arm_speed_rad_s must be finite and positive")
    scale = min(1.0, speed / DEFAULT_ARM_COMMAND_SPEED_RAD_S)
    acceleration_scale = scale * scale
    return CartesianTrajectoryLimits(
        max_linear_velocity_m_s=(
            DEFAULT_CARTESIAN_MAX_LINEAR_VELOCITY_M_S * scale
        ),
        max_linear_acceleration_m_s2=(
            DEFAULT_CARTESIAN_MAX_LINEAR_ACCELERATION_M_S2 * acceleration_scale
        ),
        max_angular_velocity_rad_s=(
            DEFAULT_CARTESIAN_MAX_ANGULAR_VELOCITY_RAD_S * scale
        ),
        max_angular_acceleration_rad_s2=(
            DEFAULT_CARTESIAN_MAX_ANGULAR_ACCELERATION_RAD_S2
            * acceleration_scale
        ),
        time_scale=scale,
    )


def cartesian_start_pose(
    measured_pose,
    goal_pose,
    previous_goal_position=None,
) -> np.ndarray:
    """Choose a trajectory start while preserving repeated target positions.

    Consecutive commands with the same XYZ are pure attitude strokes.  Starting
    each one from the current physical tracking residual would insert an
    unintended translation correction into an otherwise constant-position
    command path.  Preserve the measured attitude, but pin XYZ to the repeated
    commanded position exactly.
    """

    measured = np.asarray(measured_pose, dtype=float)
    goal = np.asarray(goal_pose, dtype=float)
    if measured.shape != (5,) or goal.shape != (5,):
        raise ValueError("Cartesian poses must contain [x, y, z, pitch, roll]")
    if not np.isfinite(measured).all() or not np.isfinite(goal).all():
        raise ValueError("Cartesian poses must be finite")
    start = measured.copy()
    if previous_goal_position is None:
        return start
    previous_position = np.asarray(previous_goal_position, dtype=float)
    if previous_position.shape != (3,) or not np.isfinite(previous_position).all():
        raise ValueError("Previous Cartesian goal position must contain three finite values")
    if np.allclose(
        goal[:3],
        previous_position,
        rtol=0.0,
        atol=_REPEATED_CARTESIAN_POSITION_TOLERANCE_M,
    ):
        start[:3] = goal[:3]
    return start


class SynchronizedQuinticTrajectory:
    """Time-scale a quintic smoothstep under per-coordinate limits."""

    def __init__(self, max_velocity, max_acceleration) -> None:
        self.max_velocity = np.asarray(max_velocity, dtype=float)
        self.max_acceleration = np.asarray(max_acceleration, dtype=float)
        if self.max_velocity.ndim != 1 or self.max_acceleration.shape != self.max_velocity.shape:
            raise ValueError("Velocity and acceleration limits must be equal-length vectors")
        if not np.isfinite(self.max_velocity).all() or not np.isfinite(
            self.max_acceleration
        ).all():
            raise ValueError("Trajectory limits must be finite")
        if (self.max_velocity <= 0.0).any() or (self.max_acceleration <= 0.0).any():
            raise ValueError("Trajectory limits must be positive")
        self.start_positions = np.zeros_like(self.max_velocity)
        self.goal_positions = np.zeros_like(self.max_velocity)
        self.duration = 0.0
        self.elapsed = 0.0
        self.is_active = False

    def start(self, start, goal) -> float:
        start_positions = np.asarray(start, dtype=float)
        goal_positions = np.asarray(goal, dtype=float)
        if start_positions.shape != self.max_velocity.shape or goal_positions.shape != (
            self.max_velocity.shape
        ):
            raise ValueError(
                f"Trajectory positions must have shape {self.max_velocity.shape}"
            )
        if not np.isfinite(start_positions).all() or not np.isfinite(goal_positions).all():
            raise ValueError("Trajectory positions must be finite")
        self.start_positions = start_positions.copy()
        self.goal_positions = goal_positions.copy()
        displacement = np.abs(self.goal_positions - self.start_positions)
        velocity_time = _MAX_QUINTIC_SLOPE * displacement / self.max_velocity
        acceleration_time = np.sqrt(
            _MAX_QUINTIC_CURVATURE * displacement / self.max_acceleration
        )
        self.duration = float(np.max(np.maximum(velocity_time, acceleration_time)))
        self.elapsed = 0.0
        self.is_active = True
        return self.duration

    def cancel(self) -> None:
        self.is_active = False

    @staticmethod
    def _smoothstep(progress: float) -> float:
        return progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))

    def update(self, dt: float) -> np.ndarray | None:
        if not self.is_active:
            return None
        time_step = float(dt)
        if not math.isfinite(time_step) or time_step < 0.0:
            raise ValueError(f"Trajectory dt must be finite and non-negative, got {dt!r}")
        if self.duration <= 1.0e-12:
            self.is_active = False
            return self.goal_positions.copy()
        self.elapsed = min(self.duration, self.elapsed + time_step)
        progress = self.elapsed / self.duration
        blend = self._smoothstep(progress)
        positions = self.start_positions + blend * (
            self.goal_positions - self.start_positions
        )
        if self.elapsed >= self.duration:
            self.is_active = False
            return self.goal_positions.copy()
        return positions


class CartesianQuinticTrajectory(SynchronizedQuinticTrajectory):
    """Five-coordinate trajectory for ``[x, y, z, pitch, roll]`` commands.

    Translation and orientation share one quintic progress variable, while
    retaining limits in their respective SI units.  Interpolating the public
    end-effector coordinates before IK keeps a pure orientation move at an
    exactly constant planned Cartesian position.
    """

    def __init__(
        self,
        max_linear_velocity_m_s: float,
        max_linear_acceleration_m_s2: float,
        max_angular_velocity_rad_s: float,
        max_angular_acceleration_rad_s2: float,
    ) -> None:
        super().__init__(
            max_velocity=[max_linear_velocity_m_s] * 3
            + [max_angular_velocity_rad_s] * 2,
            max_acceleration=[max_linear_acceleration_m_s2] * 3
            + [max_angular_acceleration_rad_s2] * 2,
        )


__all__ = [
    "CartesianTrajectoryLimits",
    "CartesianQuinticTrajectory",
    "DEFAULT_ARM_COMMAND_SPEED_RAD_S",
    "DEFAULT_CARTESIAN_MAX_ANGULAR_ACCELERATION_RAD_S2",
    "DEFAULT_CARTESIAN_MAX_ANGULAR_VELOCITY_RAD_S",
    "DEFAULT_CARTESIAN_MAX_LINEAR_ACCELERATION_M_S2",
    "DEFAULT_CARTESIAN_MAX_LINEAR_VELOCITY_M_S",
    "SynchronizedQuinticTrajectory",
    "cartesian_limits_for_arm_speed",
    "cartesian_start_pose",
]
