"""World velocity tracking, mode transitions, braking and watchdog."""

from __future__ import annotations

import math
import time

import torch
import isaaclab.utils.math as math_utils


class FlightVelocityControl:
    """Velocity functions operating on the flight controller's tensor buffers."""

    @property
    def angular_limit_latched(self) -> bool:
        return bool(self._angular_recovery)

    def _cancel_velocity_control(self) -> None:
        self.control_mode = "position"
        self._velocity_received_at = None
        self._zero_velocity_active = False
        self.velocity_target.zero_()
        self.velocity_reference.zero_()
        self.yaw_rate_target = 0.0
        self.yaw_rate_reference.zero_()
        self.velocity_control_mode = "linear"
        self.angular_velocity_target.zero_()
        self.angular_velocity_reference.zero_()
        self.angular_velocity_integral.zero_()
        self._angular_recovery = False
        self._stopped_duration = 0.0
        self.angular_recovery_reason = ""

    def _limit_velocity(self, velocity: torch.Tensor) -> torch.Tensor:
        limited = velocity.clone()
        speed = torch.linalg.vector_norm(limited[:, :2], dim=1, keepdim=True)
        limited[:, :2] *= torch.clamp(self.max_horizontal_velocity / speed.clamp(min=1.0e-6), max=1.0)
        limited[:, 2].clamp_(-self.max_vertical_velocity, self.max_vertical_velocity)
        return limited

    @staticmethod
    def _yaw(quaternion: torch.Tensor) -> torch.Tensor:
        x, y, z, w = quaternion.unbind(dim=-1)
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))

    def set_velocity_target(
        self, linear_velocity, yaw_rate: float = 0.0, *, angular_velocity=None, mode: str = "auto"
    ) -> None:
        """Accept world linear [m/s] and angular [rad/s] velocity targets.

        Receipt refreshes a steady wall-clock watchdog, independent of message
        stamps and simulation speed. Zero commands brake and hold the eventual
        stopping position; repeated zero commands do not move that hold point.
        Linear mode prioritizes XYZ velocity and heading/yaw rate. Angular mode
        prioritizes XYZ angular velocity and vertical velocity: horizontal
        velocity references cannot independently be realized by parallel rotors.
        Auto selects angular mode when angular.x/y is nonzero, otherwise linear.
        """
        if self.platform_locked:
            raise RuntimeError("drone target is locked; unlock the platform first")
        velocity = torch.as_tensor(linear_velocity, device=self.device, dtype=torch.float32)
        yaw_rate = float(yaw_rate)
        if velocity.shape != (3,) or not torch.isfinite(velocity).all() or not math.isfinite(yaw_rate):
            raise ValueError(
                "linear velocity must contain three finite values and yaw rate must be finite"
            )
        angular = torch.as_tensor(
            (0.0, 0.0, yaw_rate) if angular_velocity is None else angular_velocity,
            device=self.device,
            dtype=torch.float32,
        )
        if angular.shape != (3,) or not torch.isfinite(angular).all():
            raise ValueError("angular velocity must contain three finite values")
        if mode not in ("auto", "linear", "angular"):
            raise ValueError("velocity control mode must be auto, linear or angular")
        has_tilt_rate = bool(torch.any(angular[:2].abs() > 1.0e-6))
        if mode == "linear" and has_tilt_rate:
            raise ValueError("linear mode reserves roll/pitch for translation; use auto or angular")
        selected_mode = (
            "angular" if mode == "angular" or (mode == "auto" and has_tilt_rate) else "linear"
        )
        if self.velocity_control_mode == "angular" and selected_mode == "linear":
            self._recovery_rate_reference.copy_(self.state()[3])
        zero = bool(torch.all(velocity.abs() <= 1.0e-6)) and bool(torch.all(angular.abs() <= 1.0e-6))
        if self._angular_recovery and selected_mode == "angular" and not zero:
            raise RuntimeError(
                f"angular motion stopped ({self.angular_recovery_reason}); send zero velocity or a pose command to clear recovery"
            )
        if zero and self._zero_velocity_active:
            return
        if self.control_mode == "position" or self.velocity_control_mode != selected_mode:
            position, quaternion, measured_velocity, _angular = self.state()
            self.command[:, :3] = position
            self.command[:, 3] = self._yaw(quaternion)
            self.velocity_reference.copy_(self._limit_velocity(measured_velocity))
            self.position_integral.zero_()
            self.angular_velocity_integral.zero_()
            angular_world = math_utils.quat_apply(quaternion, _angular)
            self.angular_velocity_reference.copy_(angular_world)
            if selected_mode == "angular":
                self._angular_start_position.copy_(position[:, :2])
                self._level_duration = 0.0
        self._velocity_received_at = time.monotonic()
        self._zero_velocity_active = zero
        if zero:
            self._angular_recovery = False
            self.angular_recovery_reason = ""
            self._brake()
            return
        self.velocity_control_mode = selected_mode
        if selected_mode == "angular" and not self._bounded_attitude_control:
            self._bounded_attitude_control = True
            self._recovery_rate_reference.copy_(self.state()[3])
            self._level_duration = 0.0
        if selected_mode == "linear":
            self._angular_recovery = False
            self.angular_recovery_reason = ""
        self.velocity_target.copy_(self._limit_velocity(velocity.unsqueeze(0)))
        limits = angular.new_tensor(
            (self.max_roll_pitch_rate, self.max_roll_pitch_rate, self.max_yaw_rate)
        )
        self.angular_velocity_target.copy_(torch.maximum(-limits, torch.minimum(limits, angular)))
        self.yaw_rate_target = float(self.angular_velocity_target[0, 2])
        self.control_mode = "velocity"

    def _brake(self) -> None:
        if self.velocity_control_mode == "angular":
            _, quaternion, _, angular_velocity_b = self.state()
            self.command[:, 3] = self._yaw(quaternion)
            self._recovery_rate_reference.copy_(angular_velocity_b)
            self._bounded_attitude_control = True
        self.velocity_control_mode = "linear"
        self.velocity_target.zero_()
        self.angular_velocity_target.zero_()
        self.angular_velocity_reference.zero_()
        self.angular_velocity_integral.zero_()
        self.yaw_rate_target = 0.0
        self.control_mode = "braking"
        self.position_integral.zero_()

    def _velocity_step(self, position, quaternion, linear_velocity_w, angular_velocity_b):
        if (
            self.control_mode == "velocity"
            and self._velocity_received_at is not None
            and time.monotonic() - self._velocity_received_at >= self.velocity_command_timeout_s
        ):
            self._brake()
        delta = self.velocity_target - self.velocity_reference
        horizontal = delta[:, :2]
        change = torch.linalg.vector_norm(horizontal, dim=1, keepdim=True)
        self.velocity_reference[:, :2] += horizontal * torch.clamp(
            self.max_horizontal_acceleration * self.dt / change.clamp(min=1.0e-6), max=1.0
        )
        self.velocity_reference[:, 2] += delta[:, 2].clamp(
            -self.max_downward_acceleration * self.dt, self.max_upward_acceleration * self.dt
        )
        if self.velocity_control_mode == "angular":
            self.angular_velocity_reference += (
                self.angular_velocity_target - self.angular_velocity_reference
            ).clamp(-self.max_angular_acceleration * self.dt, self.max_angular_acceleration * self.dt)
            self.yaw_rate_reference.copy_(self.angular_velocity_reference[:, 2])
        else:
            self.yaw_rate_reference += (self.yaw_rate_target - self.yaw_rate_reference).clamp(
                -self.max_yaw_acceleration * self.dt, self.max_yaw_acceleration * self.dt
            )
        self.command[:, 3] = torch.atan2(
            torch.sin(self.command[:, 3] + self.yaw_rate_reference * self.dt),
            torch.cos(self.command[:, 3] + self.yaw_rate_reference * self.dt),
        )
        stopped = (
            torch.all(torch.linalg.vector_norm(linear_velocity_w, dim=1) < self.stop_speed)
            and torch.all(torch.linalg.vector_norm(self.velocity_reference, dim=1) < 0.01)
            and torch.all(torch.linalg.vector_norm(angular_velocity_b, dim=1) < self.stop_angular_speed)
            and torch.all(self.yaw_rate_reference.abs() < 0.01)
        )
        if self._bounded_attitude_control:
            stopped = stopped and bool(
                torch.all(self.control_up_axis_world(quaternion)[:, 2] > math.cos(math.radians(2)))
            )
        self._stopped_duration = self._stopped_duration + self.dt if stopped else 0.0
        stop_dwell = 0.4 if self._bounded_attitude_control else 0.0
        if self.control_mode == "braking" and stopped and self._stopped_duration >= stop_dwell:
            self.command[:, :3] = position
            self.command[:, 3] = self._yaw(quaternion)
            zero_active = self._zero_velocity_active
            recovering = self._angular_recovery
            recovery_reason = self.angular_recovery_reason
            self._cancel_velocity_control()
            self._zero_velocity_active = zero_active
            self._angular_recovery = recovering
            self.angular_recovery_reason = recovery_reason
            self.position_integral.zero_()
        return self.velocity_reference.clone()
