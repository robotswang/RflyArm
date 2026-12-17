"""Scenario choices resolved before constructing the Isaac Lab scene."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FlightTuning:
    position_gains: tuple[float, float, float]
    velocity_gains: tuple[float, float, float]
    max_upward_acceleration: float
    max_downward_acceleration: float
    max_yaw_torque: float

    def apply(self, flight) -> None:
        flight.k_pos.copy_(flight.k_pos.new_tensor(self.position_gains))
        flight.k_vel.copy_(flight.k_vel.new_tensor(self.velocity_gains))
        flight.max_upward_acceleration = self.max_upward_acceleration
        flight.max_downward_acceleration = self.max_downward_acceleration
        flight.max_yaw_torque = self.max_yaw_torque


@dataclass(frozen=True, slots=True)
class RuntimeProfile:
    """Explicit per-launch settings. A missing initial pose uses the USD pose."""

    target_xyzyaw: tuple[float, float, float, float]
    initial_pose: tuple[float, ...] | None = None
    airborne: bool = False
    flight_tuning: FlightTuning | None = None
    arm_command_speed_rad_s: float | None = None
    arm_physics_speed_rad_s: float | None = None
    cameras: bool = True
    camera_markers: bool = True
    # None keeps the scene's sensor schedule. Zero selects explicit render ticks.
    camera_update_period_s: float | None = None
    camera_queue_depth: int | None = None
    camera_reliability: str | None = None
    synchronized_state_queue_depth: int | None = None
    lidar: bool = False

    @property
    def force_camera_update(self) -> bool:
        return self.camera_update_period_s == 0.0
