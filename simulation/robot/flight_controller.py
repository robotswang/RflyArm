"""Geometric flight controller using Isaac Lab articulation body state."""

from __future__ import annotations

import math

import torch

import isaaclab.utils.math as math_utils
from isaaclab_contrib.controllers.lee_controller_utils import compute_desired_orientation


from simulation.robot.flight_velocity import FlightVelocityControl

CONTROL_TO_BODY_QUAT_XYZW = (0.0, 0.0, 0.0, 1.0)

class FlightController(FlightVelocityControl):
    """Track pose or prioritized six-component world-frame velocity targets.

    Flight's PhysX articulation root is ``flight_base``.  Flight state is
    read from that rigid body rather than from ``robot.data.root_*``.
    """

    def __init__(
        self,
        robot,
        dt: float,
        target=(0.0, 0.0, 1.5, 0.0),
        platform_lock=None,
    ):
        self.robot = robot
        self.device = robot.device
        self.dt = float(dt)
        if self.dt <= 0.0:
            raise ValueError(f"Flight controller dt must be positive, got {self.dt}")
        body_ids, body_names = robot.find_bodies(["flight_base"], preserve_order=True)
        if body_names != ["flight_base"]:
            raise RuntimeError(
                f"Expected one flight body named 'flight_base', got {body_names}"
            )
        self.body_id = body_ids[0]

        self.command = torch.tensor(target, device=self.device, dtype=torch.float32).repeat(robot.num_instances, 1)
        self.mass = self._to_torch(robot.data.body_mass).sum(dim=1)
        self.gravity = 9.81

        # Cascaded position-to-velocity and velocity-to-acceleration gains.  A
        # bounded velocity reference makes step commands brake early instead of
        # crossing the target at high speed.
        self.k_pos = torch.tensor((0.8, 0.8, 1.8), device=self.device)
        self.k_vel = torch.tensor((4.0, 4.0, 5.0), device=self.device)
        # Keep integral compensation weak enough that a large waypoint change
        # cannot sustain the low-frequency platform oscillation seen near the
        # ceiling.  These are the original stable flight-controller gains.
        self.k_int = torch.tensor((0.05, 0.05, 0.08), device=self.device)
        self.k_rot = torch.tensor((300.0, 300.0, 300.0), device=self.device)
        self.k_angvel = torch.tensor((125.0, 125.0, 125.0), device=self.device)
        self.position_integral = torch.zeros((robot.num_instances, 3), device=self.device)
        self.integral_limit = 1.0
        self.integral_band = 0.5
        self.max_horizontal_velocity = 2.5
        self.max_vertical_velocity = 1.5
        self.max_horizontal_acceleration = 2.2
        self.max_upward_acceleration = 4.5
        self.max_downward_acceleration = 3.5
        # The six rotors have much less yaw authority than roll/pitch authority
        # because yaw comes only from reaction torque (k_m/k_f = 0.02 m).  An
        # unbounded yaw step saturates alternating rotors. Bound the request;
        # the actuator allocator further desaturates all torques to preserve
        # collective thrust inside the actual rotor-force envelope.
        self.max_yaw_torque = 20.0
        self.rotation_matrix_buffer = torch.zeros((robot.num_instances, 3, 3), device=self.device)
        self.control_to_body_quaternion = torch.tensor(
            CONTROL_TO_BODY_QUAT_XYZW,
            device=self.device,
            dtype=torch.float32,
        ).reshape(1, 4).repeat(robot.num_instances, 1)
        self.platform_lock = platform_lock
        self.control_mode = "position"
        self.velocity_command_timeout_s = 0.5
        self.max_yaw_rate = 1.0
        self.max_yaw_acceleration = 1.5
        self.stop_speed = 0.05
        self.stop_angular_speed = 0.08
        self.velocity_target = torch.zeros_like(self.command[:, :3])
        self.velocity_reference = torch.zeros_like(self.velocity_target)
        self.yaw_rate_target = 0.0
        self.yaw_rate_reference = torch.zeros_like(self.command[:, 3])
        self._velocity_received_at: float | None = None
        self._zero_velocity_active = False
        self.velocity_control_mode = "linear"
        self.max_roll_pitch_rate = 0.5
        self.max_angular_acceleration = 1.5
        self.max_rate_control_tilt = math.radians(10.0)
        self.max_rate_horizontal_speed = 0.8
        self.max_rate_horizontal_distance = 0.75
        self._angular_start_position = torch.zeros_like(self.velocity_target[:, :2])
        self.angular_recovery_reason = ""
        self.angular_velocity_target = torch.zeros_like(self.velocity_target)
        self.angular_velocity_reference = torch.zeros_like(self.velocity_target)
        self.angular_velocity_integral = torch.zeros_like(self.velocity_target)
        self.rate_gain = self.k_angvel.clone()
        self.rate_integral_gain = torch.tensor((250.0, 250.0, 15.0), device=self.device)
        self.rate_integral_limit = torch.tensor((0.03, 0.03, 0.5), device=self.device)
        self._angular_recovery = False
        # Keep a bounded attitude cascade during tilt recovery. Hand back to
        # the original pose/linear path only after remaining level and slow.
        self._bounded_attitude_control = False
        self._recovery_rate_reference = torch.zeros_like(self.velocity_target)
        self._stopped_duration = 0.0
        self._level_duration = 0.0

    def _to_torch(self, array) -> torch.Tensor:
        value = getattr(array, "torch", array)
        return value.to(self.device) if torch.is_tensor(value) else torch.as_tensor(value, device=self.device)

    @property
    def mass_kg(self) -> float:
        return float(self.mass[0].item())

    @property
    def preserve_collective_thrust(self) -> bool:
        """Use collective-priority allocation after entering angular control.

        The legacy pose gains were tuned with the original motor clipping.
        Keep that allocation until angular priority enables the bounded
        attitude cascade; those two changes must be used together.
        """
        return self._bounded_attitude_control

    @property
    def target_position(self) -> torch.Tensor:
        return self.command[0, :3]

    @property
    def platform_locked(self) -> bool:
        return bool(self.platform_lock is not None and self.platform_lock.locked)

    @property
    def locked_body_pose(self) -> torch.Tensor | None:
        return None if self.platform_lock is None else self.platform_lock.locked_body_pose

    def set_target(self, position, yaw: float = 0.0) -> None:
        if self.platform_locked:
            raise RuntimeError("drone target is locked; unlock the platform first")
        new_position = torch.as_tensor(
            position,
            device=self.device,
            dtype=torch.float32,
        )
        if new_position.shape != (3,) or not torch.isfinite(new_position).all() or not math.isfinite(yaw):
            raise ValueError("position must contain three finite values and yaw must be finite")
        if self.control_mode != "position":
            self.position_integral.zero_()
        if self.velocity_control_mode == "angular":
            self._recovery_rate_reference.copy_(self.state()[3])
        self._cancel_velocity_control()
        changed_axes = torch.abs(self.command[:, :3] - new_position) > 1.0e-6
        integral_decay = torch.where(
            changed_axes,
            torch.zeros_like(self.position_integral),
            torch.ones_like(self.position_integral),
        )
        self.position_integral.mul_(integral_decay)
        self.command[:, :3] = new_position
        self.command[:, 3] = float(yaw)
        # Preserve integral compensation on axes whose command did not change.
        # This is important during the final vertical approach: repeated z-only
        # ROS commands must not discard the x/y force needed to resist contact
        # friction at the ceiling.

    def hold_current_pose(self) -> None:
        """Reacquire position control after an external thrust/torque command."""
        position, quaternion, _, _ = self.state()
        self.position_integral.zero_()
        self.set_target(position[0], yaw=float(self._yaw(quaternion)[0]))

    def lock_platform(self) -> None:
        """Lock the platform while resetting controller integral state."""

        if self.platform_lock is None:
            raise RuntimeError("platform FixedJoint was not configured")
        if self.platform_locked:
            return
        locked_pose = self.platform_lock.lock()
        self._cancel_velocity_control()
        self._recovery_rate_reference.zero_()
        self.angular_velocity_integral.zero_()
        self.command[:, :2] = locked_pose[:, :2]
        self.position_integral.zero_()

    def unlock_platform(self) -> None:
        """Release the platform without stopping the flight controller."""

        if self.platform_lock is None:
            raise RuntimeError("platform FixedJoint was not configured")
        if not self.platform_locked:
            return
        current_pose = self.platform_lock.unlock()
        self._cancel_velocity_control()
        self._recovery_rate_reference.zero_()
        self.angular_velocity_integral.zero_()
        self.command[:, :3] = current_pose[:, :3]
        self.position_integral.zero_()

    def state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pose = self._to_torch(self.robot.data.body_link_pose_w)[:, self.body_id]
        velocity = self._to_torch(self.robot.data.body_com_vel_w)[:, self.body_id]
        position = pose[:, :3]
        quaternion = pose[:, 3:]
        linear_velocity_w = velocity[:, :3]
        angular_velocity_w = velocity[:, 3:]
        angular_velocity_b = math_utils.quat_apply_inverse(quaternion, angular_velocity_w)
        return position, quaternion, linear_velocity_w, angular_velocity_b

    def control_up_axis_world(self, quaternion: torch.Tensor | None = None) -> torch.Tensor:
        """Return the Z-up control axis expressed in world coordinates."""
        if quaternion is None:
            _position, quaternion, _linear, _angular = self.state()
        rotation = math_utils.matrix_from_quat(quaternion)
        return rotation[:, :, 2]

    def _rate_torque(self, reference_b, actual_b, limits):
        error = reference_b - actual_b
        candidate = (self.angular_velocity_integral + error * self.dt).clamp(
            -self.rate_integral_limit, self.rate_integral_limit
        )
        raw = self.rate_gain * error + self.rate_integral_gain * candidate
        # Do not accumulate further error toward an already saturated torque.
        outward = (raw.abs() > limits) & (raw * error > 0)
        self.angular_velocity_integral.copy_(torch.where(outward, self.angular_velocity_integral, candidate))
        return (self.rate_gain * error + self.rate_integral_gain * self.angular_velocity_integral).clamp(-limits, limits)

    def compute(self) -> torch.Tensor:
        position, quaternion, linear_velocity_w, angular_velocity_b = self.state()
        if self._bounded_attitude_control and self.velocity_control_mode == "linear":
            # Hand back to the proven pose/translation controller only after
            # recovery has remained near level and slow. Continuing the rate
            # recovery loop indefinitely can sustain small motor oscillations.
            near_hover = (
                bool(torch.all(self.control_up_axis_world(quaternion)[:, 2] > math.cos(math.radians(2.0))))
                and bool(torch.all(torch.linalg.vector_norm(linear_velocity_w[:, :2], dim=1) < 0.4))
                and bool(torch.all(torch.linalg.vector_norm(angular_velocity_b, dim=1) < 0.15))
            )
            self._level_duration = self._level_duration + self.dt if near_hover else 0.0
            if self._level_duration >= 0.3:
                self._bounded_attitude_control = False
                self.angular_velocity_integral.zero_()
                self._recovery_rate_reference.zero_()
        if self.control_mode == "velocity" and self.velocity_control_mode == "angular":
            reason = ""
            if torch.any(self.control_up_axis_world(quaternion)[:, 2] < math.cos(self.max_rate_control_tilt)):
                reason = "tilt limit"
            elif torch.any(torch.linalg.vector_norm(linear_velocity_w[:, :2], dim=1) >= self.max_rate_horizontal_speed):
                reason = "horizontal speed limit"
            elif torch.any(torch.linalg.vector_norm(position[:, :2] - self._angular_start_position, dim=1) >= self.max_rate_horizontal_distance):
                reason = "horizontal distance limit"
            if reason:
                self._angular_recovery = True
                self.angular_recovery_reason = reason
                self._brake()
        if self.control_mode != "position":
            desired_velocity_w = self._velocity_step(
                position, quaternion, linear_velocity_w, angular_velocity_b
            )
        else:
            desired_velocity_w = self._limit_velocity(
                self.k_pos * (self.command[:, :3] - position)
            )
        position_error = self.command[:, :3] - position

        if not self.platform_locked and self.control_mode == "position":
            in_band = torch.linalg.vector_norm(position_error, dim=1) < self.integral_band
            self.position_integral[in_band] += position_error[in_band] * self.dt
            self.position_integral[~in_band] = 0.0
        self.position_integral.clamp_(-self.integral_limit, self.integral_limit)

        velocity_gain = self.k_vel.clone()
        if self._bounded_attitude_control and self.velocity_control_mode == "linear":
            velocity_gain[:2] = 2.0
        desired_acceleration_w = (
            velocity_gain * (desired_velocity_w - linear_velocity_w)
            + self.k_int * self.position_integral
        )

        horizontal = desired_acceleration_w[:, :2]
        horizontal_norm = torch.linalg.vector_norm(horizontal, dim=1, keepdim=True)
        horizontal_scale = torch.clamp(
            self.max_horizontal_acceleration / torch.clamp(horizontal_norm, min=1.0e-6),
            max=1.0,
        )
        desired_acceleration_w[:, :2] = horizontal * horizontal_scale
        desired_acceleration_w[:, 2].clamp_(
            -self.max_downward_acceleration,
            self.max_upward_acceleration,
        )

        desired_acceleration_w[:, 2] += self.gravity
        desired_force_w = self.mass[:, None] * desired_acceleration_w

        thrust_axis_w = self.control_up_axis_world(quaternion)
        if self.control_mode == "velocity" and self.velocity_control_mode == "angular":
            # Four independent actuator channels: collective thrust plus three
            # body torques. Here collective thrust prioritizes vertical speed.
            # Horizontal acceleration necessarily follows the current tilt.
            total_thrust = (desired_force_w[:, 2] / thrust_axis_w[:, 2].clamp(min=0.2)).clamp(min=0.0)
            desired_rate_b = math_utils.quat_apply_inverse(quaternion, self.angular_velocity_reference)
            torque = self._rate_torque(desired_rate_b, angular_velocity_b,
                                      angular_velocity_b.new_tensor((50.0, 50.0, self.max_yaw_torque)))
            wrench = torch.zeros((self.robot.num_instances, 6), device=self.device)
            wrench[:, 2] = total_thrust
            wrench[:, 3:] = torque
            return wrench
        total_thrust = torch.sum(desired_force_w * thrust_axis_w, dim=1).clamp(min=0.0)
        desired_control_quaternion = compute_desired_orientation(
            desired_force_w, self.command[:, 3], self.rotation_matrix_buffer
        )
        desired_quaternion = math_utils.quat_mul(
            desired_control_quaternion, self.control_to_body_quaternion
        )

        error_quaternion = math_utils.quat_mul(math_utils.quat_inv(quaternion), desired_quaternion)
        error_rotation = math_utils.matrix_from_quat(error_quaternion)
        skew = error_rotation.transpose(-1, -2) - error_rotation
        rotation_error = 0.5 * torch.stack(
            (-skew[:, 1, 2], skew[:, 0, 2], -skew[:, 0, 1]), dim=1
        )
        desired_angular_velocity_w = torch.zeros_like(angular_velocity_b)
        desired_angular_velocity_w[:, 2] = self.yaw_rate_reference
        desired_angular_velocity_b = math_utils.quat_apply_inverse(quaternion, desired_angular_velocity_w)
        torque = -self.k_rot * rotation_error - self.k_angvel * (angular_velocity_b - desired_angular_velocity_b)
        if self._bounded_attitude_control:
            # Returning from sustained tilt is a large attitude step. Bound
            # the recovery rate and torque so motor lag cannot amplify the
            # old high-gain pose controller into an attitude oscillation.
            rate_limit = angular_velocity_b.new_tensor((0.6, 0.6, 0.3))
            acceleration_limit = angular_velocity_b.new_tensor((3.0, 3.0, 0.5)) * self.dt
            recovery_rate = (desired_angular_velocity_b - 2.4 * rotation_error).clamp(-rate_limit, rate_limit)
            self._recovery_rate_reference += (recovery_rate - self._recovery_rate_reference).clamp(
                -acceleration_limit, acceleration_limit
            )
            torque = self.rate_gain * (self._recovery_rate_reference - angular_velocity_b)
            torque[:, :2].clamp_(-10.0, 10.0)
        torque[:, 2].clamp_(-self.max_yaw_torque, self.max_yaw_torque)

        wrench = torch.zeros((self.robot.num_instances, 6), device=self.device)
        # The virtual rotor allocation maps positive rotor thrust to body +Z.
        wrench[:, 2] = total_thrust
        wrench[:, 3:] = torque
        return wrench
