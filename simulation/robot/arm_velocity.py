"""Bounded velocity targets for the five active joints."""

import time

import torch


class ArmVelocityControl:
    """Integrate velocity targets and preserve the stop point on mode changes."""

    def enter_position_mode(self) -> None:
        """Cancel velocity control without moving the integrated hold point."""
        if self.control_mode != "position":
            self.target.copy_(self.commanded)
            self._clear_velocity_feedforward = True
        self.control_mode = "position"
        self.velocity_target.zero_()
        self.velocity_reference.zero_()
        self._velocity_received_at = None
        self._zero_velocity_active = False

    def set_named_velocity_targets(self, names, velocities) -> None:
        """Accept a complete named five-axis velocity command in rad/s.

        Reject invalid messages atomically; name order may vary. The gripper
        and passive linkage joints never belong to this control vector.
        """
        if (
            len(names) != 5
            or len(velocities) != 5
            or len(set(names)) != 5
            or set(names) != set(self.joint_names)
        ):
            raise ValueError(f"Velocity command requires exactly {self.joint_names}, once each")
        values = dict(zip(names, velocities))
        velocity = torch.tensor(
            [float(values[n]) for n in self.joint_names], device=self.device
        ).reshape(1, 5)
        if not bool(torch.isfinite(velocity).all()):
            raise ValueError("Joint velocities must be finite")
        zero = bool(torch.all(velocity.abs() <= 1e-8))
        if zero and self._zero_velocity_active:
            return
        if self.control_mode == "position":
            self.commanded.copy_(self.positions())
            self.target.copy_(self.commanded)
            measured_rate = self._to_torch(self.robot.data.joint_vel)[:, self.joint_ids]
            self.velocity_reference.copy_(
                measured_rate.clamp(-self.max_joint_velocity_rad_s, self.max_joint_velocity_rad_s)
            )
        self.velocity_target.copy_(
            velocity.clamp(-self.max_joint_velocity_rad_s, self.max_joint_velocity_rad_s)
        )
        self._velocity_received_at = time.monotonic()
        self._zero_velocity_active = zero
        self.control_mode = "braking" if zero else "velocity"

    def _update_velocity(self, dt: float) -> None:
        if (
            self.control_mode == "velocity"
            and time.monotonic() - self._velocity_received_at >= self.velocity_command_timeout_s
        ):
            self.velocity_target.zero_()
            self.control_mode = "braking"
        lower = self.velocity_joint_limits[:, 0].unsqueeze(0)
        upper = self.velocity_joint_limits[:, 1].unsqueeze(0)
        measured = self.positions()
        positive_distance = (
            torch.minimum(upper - self.commanded, upper - measured) - self.velocity_limit_margin_rad
        )
        negative_distance = (
            torch.minimum(self.commanded - lower, measured - lower) - self.velocity_limit_margin_rad
        )
        accel = self.max_joint_acceleration_rad_s2
        positive_rate = torch.sqrt(2 * accel * positive_distance.clamp(min=0))
        negative_rate = torch.sqrt(2 * accel * negative_distance.clamp(min=0))
        desired = torch.maximum(-negative_rate, torch.minimum(positive_rate, self.velocity_target))
        self.velocity_reference += (desired - self.velocity_reference).clamp(-accel * dt, accel * dt)
        # A final step bound keeps position references inside limits even if
        # velocity mode starts very close to a limit with outward momentum.
        self.velocity_reference.copy_(
            torch.maximum(
                (lower - self.commanded) / dt,
                torch.minimum((upper - self.commanded) / dt, self.velocity_reference),
            )
        )
        self.commanded.add_(self.velocity_reference * dt).clamp_(lower, upper)
        self.target.copy_(self.commanded)
        self.robot.set_joint_position_target_index(target=self.commanded, joint_ids=self.joint_ids)
        self.robot.set_joint_velocity_target_index(
            target=self.velocity_reference, joint_ids=self.joint_ids
        )
        if self.control_mode == "braking" and bool(torch.all(self.velocity_reference.abs() < 1e-6)):
            self.control_mode = "position"
            self._velocity_received_at = None
