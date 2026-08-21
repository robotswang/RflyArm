"""Task-local geometric flight control for the free RFlyArm hover task.

The controller is deliberately implemented inside this task package.  It is
an internal zero-dimensional :class:`~isaaclab.managers.ActionTerm`: PPO does
not command the rotors, while ``apply_actions`` still runs at every physics
substep and writes the resulting body wrench through the local multirotor
dynamics model.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab_contrib.controllers.lee_controller_utils import compute_desired_orientation

from .multirotor_dynamics import MultirotorDynamics
from .spec import (
    FLIGHT_BODY_NAME,
    MAX_THRUST_N,
    ROTOR_TAU_DECREASE_S,
    ROTOR_TAU_INCREASE_S,
)


def _to_torch(value, device: torch.device) -> torch.Tensor:
    value = getattr(value, "torch", value)
    if torch.is_tensor(value):
        return value.to(device=device)
    return torch.as_tensor(value, device=device)


class GeometricFlightController:
    """Track a fixed world-frame position and yaw with a geometric wrench."""

    def __init__(
        self,
        robot,
        dt: float,
        *,
        body_name: str = FLIGHT_BODY_NAME,
        target_position: tuple[float, float, float] | torch.Tensor = (0.0, 0.0, 5.0),
        target_yaw: float = 0.0,
        gravity_m_s2: float = 9.81,
        integral_gain: tuple[float, float, float] = (0.05, 0.05, 0.08),
        integral_limit: float = 1.0,
        integral_band: float = 0.5,
    ) -> None:
        self.robot = robot
        self.device = robot.device
        self.dt = float(dt)
        if self.dt <= 0.0:
            raise ValueError(f"Flight controller dt must be positive, got {self.dt}")

        body_ids, body_names = robot.find_bodies([body_name], preserve_order=True)
        if body_names != [body_name]:
            raise RuntimeError(f"Expected one flight body named {body_name!r}, got {body_names}")
        self.body_id = int(body_ids[0])

        self.mass = self._body_mass()
        self.gravity = float(gravity_m_s2)
        self.command = torch.zeros((robot.num_instances, 4), device=self.device, dtype=torch.float32)
        target = torch.as_tensor(target_position, device=self.device, dtype=torch.float32)
        if target.shape == (3,):
            target = target.view(1, 3).expand(robot.num_instances, -1)
        elif target.shape != (robot.num_instances, 3):
            raise ValueError(
                "target position must have shape (3,) or "
                f"({robot.num_instances}, 3), got {tuple(target.shape)}"
            )
        self.command[:, :3] = target
        self.command[:, 3] = float(target_yaw)

        # These gains are the stable geometric controller values used by the
        # RFlyArm simulator, kept local so this task has no shared-code import.
        self.k_pos = torch.tensor((0.8, 0.8, 1.8), device=self.device)
        self.k_vel = torch.tensor((4.0, 4.0, 5.0), device=self.device)
        self.k_int = torch.tensor(integral_gain, device=self.device)
        self.k_rot = torch.tensor((300.0, 300.0, 300.0), device=self.device)
        self.k_angvel = torch.tensor((125.0, 125.0, 125.0), device=self.device)
        self.position_integral = torch.zeros((robot.num_instances, 3), device=self.device)
        self.integral_limit = float(integral_limit)
        self.integral_band = float(integral_band)
        self.max_horizontal_velocity = 2.5
        self.max_vertical_velocity = 1.5
        self.max_horizontal_acceleration = 2.2
        self.max_upward_acceleration = 4.5
        self.max_downward_acceleration = 3.5
        self.max_yaw_torque = 20.0
        self.rotation_matrix_buffer = torch.zeros(
            (robot.num_instances, 3, 3), device=self.device, dtype=torch.float32
        )
        # The local allocation expects positive thrust along body +Z.  The
        # model's quaternions use Isaac Lab's xyzw convention.
        self.control_to_body_quaternion = torch.zeros(
            (robot.num_instances, 4), device=self.device, dtype=torch.float32
        )
        self.control_to_body_quaternion[:, 3] = 1.0

        self.position_integral.zero_()

    def _body_mass(self) -> torch.Tensor:
        body_mass = _to_torch(self.robot.data.body_mass, self.device).to(dtype=torch.float32)
        if body_mass.ndim == 1:
            return body_mass.sum().expand(self.robot.num_instances)
        return body_mass.sum(dim=-1)

    @property
    def target_position(self) -> torch.Tensor:
        return self.command[:, :3]

    def set_target(self, position, yaw: float | None = None) -> None:
        target = torch.as_tensor(position, device=self.device, dtype=torch.float32)
        if target.shape == (3,):
            target = target.view(1, 3).expand(self.robot.num_instances, -1)
        elif target.shape != (self.robot.num_instances, 3):
            raise ValueError(
                "target position must have shape (3,) or "
                f"({self.robot.num_instances}, 3), got {tuple(target.shape)}"
            )
        changed_axes = torch.abs(self.command[:, :3] - target) > 1.0e-6
        self.position_integral.masked_fill_(changed_axes, 0.0)
        self.command[:, :3] = target
        if yaw is not None:
            self.command[:, 3] = float(yaw)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.position_integral[ids] = 0.0

    def _state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        data = self.robot.data
        # ``body_*`` is the stable articulation API.  Keep a fallback for
        # Isaac Lab builds exposing the older link/COM aliases.
        position = getattr(data, "body_pos_w", None)
        quaternion = getattr(data, "body_quat_w", None)
        linear_velocity = getattr(data, "body_lin_vel_w", None)
        angular_velocity = getattr(data, "body_ang_vel_w", None)
        if position is None or quaternion is None or linear_velocity is None or angular_velocity is None:
            pose = _to_torch(data.body_link_pose_w, self.device)
            velocity = _to_torch(data.body_com_vel_w, self.device)
            position = pose[..., :3]
            quaternion = pose[..., 3:]
            linear_velocity = velocity[..., :3]
            angular_velocity = velocity[..., 3:]
        else:
            position = _to_torch(position, self.device)
            quaternion = _to_torch(quaternion, self.device)
            linear_velocity = _to_torch(linear_velocity, self.device)
            angular_velocity = _to_torch(angular_velocity, self.device)

        position = position[:, self.body_id]
        quaternion = quaternion[:, self.body_id]
        linear_velocity = linear_velocity[:, self.body_id]
        angular_velocity = angular_velocity[:, self.body_id]
        quaternion = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1.0e-8)
        angular_velocity_body = math_utils.quat_apply_inverse(quaternion, angular_velocity)
        return position, quaternion, linear_velocity, angular_velocity_body

    def compute_wrench(self) -> torch.Tensor:
        """Return the local allocation wrench ``[Fz, tau_x, tau_y, tau_z]``."""

        position, quaternion, linear_velocity_w, angular_velocity_b = self._state()
        position_error = self.command[:, :3] - position

        in_band = torch.linalg.vector_norm(position_error, dim=1) < self.integral_band
        self.position_integral[in_band] += position_error[in_band] * self.dt
        self.position_integral[~in_band] = 0.0
        self.position_integral.clamp_(-self.integral_limit, self.integral_limit)

        desired_velocity_w = self.k_pos * position_error
        horizontal_speed = torch.linalg.vector_norm(desired_velocity_w[:, :2], dim=1, keepdim=True)
        desired_velocity_w[:, :2] *= torch.clamp(
            self.max_horizontal_velocity / torch.clamp(horizontal_speed, min=1.0e-6), max=1.0
        )
        desired_velocity_w[:, 2].clamp_(-self.max_vertical_velocity, self.max_vertical_velocity)

        desired_acceleration_w = self.k_vel * (desired_velocity_w - linear_velocity_w)
        desired_acceleration_w += self.k_int * self.position_integral
        horizontal = desired_acceleration_w[:, :2]
        horizontal_norm = torch.linalg.vector_norm(horizontal, dim=1, keepdim=True)
        desired_acceleration_w[:, :2] = horizontal * torch.clamp(
            self.max_horizontal_acceleration / torch.clamp(horizontal_norm, min=1.0e-6), max=1.0
        )
        desired_acceleration_w[:, 2].clamp_(-self.max_downward_acceleration, self.max_upward_acceleration)
        desired_acceleration_w[:, 2] += self.gravity
        desired_force_w = self.mass[:, None] * desired_acceleration_w

        body_z_world = math_utils.matrix_from_quat(quaternion)[:, :, 2]
        total_thrust = torch.sum(desired_force_w * body_z_world, dim=1).clamp_min(0.0)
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
        torque = -self.k_rot * rotation_error - self.k_angvel * angular_velocity_b
        torque[:, 2].clamp_(-self.max_yaw_torque, self.max_yaw_torque)

        wrench = torch.cat((total_thrust.unsqueeze(-1), torque), dim=-1)
        return torch.nan_to_num(wrench, nan=0.0, posinf=0.0, neginf=0.0)


class FlightControllerAction(ActionTerm):
    """Internal zero-dimensional action term running the geometric flight loop."""

    cfg: "FlightControllerActionCfg"

    def __init__(self, cfg: "FlightControllerActionCfg", env) -> None:
        super().__init__(cfg, env)
        self._raw_actions = torch.zeros((self.num_envs, 0), device=self.device, dtype=torch.float32)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        target_position = torch.as_tensor(
            cfg.target_position, device=self.device, dtype=torch.float32
        ).view(1, 3).expand(self.num_envs, -1)
        if cfg.target_is_env_local:
            env_origins = _to_torch(env.scene.env_origins, self.device).to(dtype=torch.float32)
            target_position = target_position + env_origins
        self._controller = GeometricFlightController(
            self._asset,
            dt=float(env.sim.cfg.dt),
            body_name=cfg.body_name,
            target_position=target_position,
            target_yaw=cfg.target_yaw,
            gravity_m_s2=cfg.gravity_m_s2,
            integral_gain=cfg.integral_gain,
            integral_limit=cfg.integral_limit,
            integral_band=cfg.integral_band,
        )
        self._dynamics = MultirotorDynamics(
            self._asset,
            dt=float(env.sim.cfg.dt),
            body_name=cfg.body_name,
            max_thrust_n=cfg.max_rotor_thrust_n,
            tau_increase_s=cfg.rotor_tau_increase_s,
            tau_decrease_s=cfg.rotor_tau_decrease_s,
            initial_total_thrust_n=self._controller.mass * self._controller.gravity,
        )
        self._export_IO_descriptor = False
        self.reset(None)

    @property
    def action_dim(self) -> int:
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def controller(self) -> GeometricFlightController:
        return self._controller

    @property
    def multirotor_dynamics(self) -> MultirotorDynamics:
        return self._dynamics

    @property
    def actual_rotor_thrusts(self) -> torch.Tensor:
        return self._dynamics.last_applied

    @property
    def target_rotor_thrusts(self) -> torch.Tensor:
        return self._dynamics.last_target

    @property
    def actual_wrench(self) -> torch.Tensor:
        return self._dynamics.last_applied_wrench

    @property
    def allocation_error(self) -> torch.Tensor:
        return self._dynamics.last_allocation_error

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"Expected internal flight action shape {tuple(self._raw_actions.shape)}, "
                f"got {tuple(actions.shape)}"
            )
        if not bool(torch.isfinite(actions).all().item()):
            raise ValueError("Internal flight action contains NaN or Inf")

    def apply_actions(self) -> None:
        # ActionManager invokes this once per physics step.  This is the only
        # place where the policy-independent controller advances its motors.
        self._dynamics.apply_wrench(self._controller.compute_wrench())

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._controller.reset(ids)
        self._dynamics.reset_idx(ids)

    def reset_idx(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        self.reset(env_ids)


@configclass
class FlightControllerActionCfg(ActionTermCfg):
    """Configuration for the internal geometric flight controller."""

    class_type: type[ActionTerm] = FlightControllerAction
    asset_name: str = "robot"
    body_name: str = FLIGHT_BODY_NAME
    target_position: tuple[float, float, float] = (0.0, 0.0, 5.0)
    target_is_env_local: bool = True
    target_yaw: float = 0.0
    gravity_m_s2: float = 9.81
    integral_gain: tuple[float, float, float] = (0.05, 0.05, 0.08)
    integral_limit: float = 1.0
    integral_band: float = 0.5
    max_rotor_thrust_n: float = MAX_THRUST_N
    rotor_tau_increase_s: float = ROTOR_TAU_INCREASE_S
    rotor_tau_decrease_s: float = ROTOR_TAU_DECREASE_S


__all__ = [
    "FlightControllerAction",
    "FlightControllerActionCfg",
    "GeometricFlightController",
]
