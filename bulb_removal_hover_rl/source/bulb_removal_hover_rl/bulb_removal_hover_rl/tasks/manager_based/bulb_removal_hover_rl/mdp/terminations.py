# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Success and safety terminations for the free-flight bulb task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.terminations import joint_pos_out_of_limit
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg

from .rewards import (
    _as_torch,
    _effective_grasp_mask,
    _flight_body_state,
    _hover_reference,
    _hover_stable_mask,
    _screw_angle,
    _tilt_angle,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def robot_joint_limit(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Terminate when a selected robot joint crosses its hard limit."""

    return joint_pos_out_of_limit(env, asset_cfg)


def _bulb_rotation_success_condition(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    gripper_asset_cfg: SceneEntityCfg,
    robot_asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
    effective_grasp_threshold: float,
    align_ee_threshold: float,
    fingertip_axial_threshold: float,
    gripper_closed_threshold: float,
    hover_position_threshold: float,
    hover_tilt_threshold: float,
    hover_linear_velocity_threshold: float,
    hover_angular_velocity_threshold: float,
    body_name: str,
    hover_position: tuple[float, float, float] | None,
    hover_orientation: tuple[float, float, float, float] | None,
) -> torch.Tensor:
    if target_angle_rad <= 0.0:
        raise ValueError("target_angle_rad must be positive")
    effective_grasp = _effective_grasp_mask(
        env,
        effective_grasp_threshold,
        align_ee_threshold,
        fingertip_axial_threshold,
        gripper_closed_threshold,
        gripper_asset_cfg,
    )
    stable_hover = _hover_stable_mask(
        env,
        robot_asset_cfg,
        body_name,
        hover_position_threshold,
        hover_tilt_threshold,
        hover_linear_velocity_threshold,
        hover_angular_velocity_threshold,
        hover_position,
        hover_orientation,
    )
    return (_screw_angle(env, asset_cfg) >= float(target_angle_rad)) & effective_grasp & stable_hover


def bulb_rotation_success(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    gripper_asset_cfg: SceneEntityCfg,
    robot_asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
    effective_grasp_threshold: float,
    align_ee_threshold: float,
    fingertip_axial_threshold: float,
    gripper_closed_threshold: float,
    hover_position_threshold: float,
    hover_tilt_threshold: float,
    hover_linear_velocity_threshold: float,
    hover_angular_velocity_threshold: float,
    body_name: str = "flight_base",
    hover_position: tuple[float, float, float] | None = None,
    hover_orientation: tuple[float, float, float, float] | None = None,
) -> torch.Tensor:
    """Succeed only after 30-degree rotation with a valid grasp and stable hover."""

    return _bulb_rotation_success_condition(
        env,
        asset_cfg,
        gripper_asset_cfg,
        robot_asset_cfg,
        target_angle_rad,
        effective_grasp_threshold,
        align_ee_threshold,
        fingertip_axial_threshold,
        gripper_closed_threshold,
        hover_position_threshold,
        hover_tilt_threshold,
        hover_linear_velocity_threshold,
        hover_angular_velocity_threshold,
        body_name,
        hover_position,
        hover_orientation,
    )


class SustainedBulbRotationSuccess(ManagerTermBase):
    """Require the full success condition for a configurable hold duration."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        hold_time_s = float(cfg.params.get("hold_time_s", 0.0))
        self.required_steps = max(1, math.ceil(hold_time_s / float(env.step_dt)))
        self.consecutive_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.consecutive_steps[ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        gripper_asset_cfg: SceneEntityCfg,
        robot_asset_cfg: SceneEntityCfg,
        target_angle_rad: float,
        effective_grasp_threshold: float,
        align_ee_threshold: float,
        fingertip_axial_threshold: float,
        gripper_closed_threshold: float,
        hover_position_threshold: float,
        hover_tilt_threshold: float,
        hover_linear_velocity_threshold: float,
        hover_angular_velocity_threshold: float,
        hold_time_s: float = 0.2,
        body_name: str = "flight_base",
        hover_position: tuple[float, float, float] | None = None,
        hover_orientation: tuple[float, float, float, float] | None = None,
    ) -> torch.Tensor:
        del hold_time_s  # parsed once in __init__
        condition = _bulb_rotation_success_condition(
            env,
            asset_cfg,
            gripper_asset_cfg,
            robot_asset_cfg,
            target_angle_rad,
            effective_grasp_threshold,
            align_ee_threshold,
            fingertip_axial_threshold,
            gripper_closed_threshold,
            hover_position_threshold,
            hover_tilt_threshold,
            hover_linear_velocity_threshold,
            hover_angular_velocity_threshold,
            body_name,
            hover_position,
            hover_orientation,
        )
        self.consecutive_steps[:] = torch.where(
            condition, self.consecutive_steps + 1, torch.zeros_like(self.consecutive_steps)
        )
        return self.consecutive_steps >= self.required_steps


def hover_position_out(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    max_horizontal_distance: float,
    max_vertical_distance: float,
    body_name: str = "flight_base",
    hover_position: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """Fail on excessive horizontal drift or altitude error."""

    position, _, _, _ = _flight_body_state(env, asset_cfg, body_name)
    reference_position, _ = _hover_reference(env, asset_cfg, hover_position, None)
    error = position - reference_position
    horizontal_out = torch.linalg.vector_norm(error[:, :2], dim=-1) > float(max_horizontal_distance)
    vertical_out = error[:, 2].abs() > float(max_vertical_distance)
    return horizontal_out | vertical_out


def horizontal_drift_out(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    max_horizontal_distance: float,
    body_name: str = "flight_base",
    hover_position: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """Fail only on horizontal drift."""

    position, _, _, _ = _flight_body_state(env, asset_cfg, body_name)
    reference_position, _ = _hover_reference(env, asset_cfg, hover_position, None)
    return torch.linalg.vector_norm((position - reference_position)[:, :2], dim=-1) > float(
        max_horizontal_distance
    )


def height_error_out(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    max_vertical_distance: float,
    body_name: str = "flight_base",
    hover_position: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """Fail only on altitude error."""

    position, _, _, _ = _flight_body_state(env, asset_cfg, body_name)
    reference_position, _ = _hover_reference(env, asset_cfg, hover_position, None)
    return (position[:, 2] - reference_position[:, 2]).abs() > float(max_vertical_distance)


def attitude_out(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    max_tilt_rad: float,
    body_name: str = "flight_base",
    hover_orientation: tuple[float, float, float, float] | None = None,
) -> torch.Tensor:
    """Fail when roll/pitch tilt exceeds the safety envelope; yaw is ignored."""

    _, orientation, _, _ = _flight_body_state(env, asset_cfg, body_name)
    _, reference_orientation = _hover_reference(env, asset_cfg, None, hover_orientation)
    return _tilt_angle(orientation, reference_orientation) > float(max_tilt_rad)


def flight_linear_speed_out(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    max_speed_m_s: float,
    body_name: str = "flight_base",
) -> torch.Tensor:
    """Fail before excessive flight-body linear speed can destabilize PhysX."""

    if max_speed_m_s <= 0.0:
        raise ValueError(f"max_speed_m_s must be positive, got {max_speed_m_s}")
    linear_velocity = _flight_body_state(env, asset_cfg, body_name)[2]
    finite = torch.isfinite(linear_velocity).all(dim=-1)
    speed = torch.linalg.vector_norm(linear_velocity, dim=-1)
    return (~finite) | (speed > float(max_speed_m_s))


def flight_angular_speed_out(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    max_speed_rad_s: float,
    body_name: str = "flight_base",
) -> torch.Tensor:
    """Fail before excessive flight-body angular speed can destabilize PhysX."""

    if max_speed_rad_s <= 0.0:
        raise ValueError(f"max_speed_rad_s must be positive, got {max_speed_rad_s}")
    angular_velocity = _flight_body_state(env, asset_cfg, body_name)[3]
    finite = torch.isfinite(angular_velocity).all(dim=-1)
    speed = torch.linalg.vector_norm(angular_velocity, dim=-1)
    return (~finite) | (speed > float(max_speed_rad_s))


def illegal_contact(
    env: ManagerBasedRLEnv,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Fail when any selected body exceeds a peak contact-force threshold."""

    sensor = env.scene.sensors[sensor_cfg.name]
    history = _as_torch(sensor.data.net_forces_w_history)
    peak_force = torch.linalg.vector_norm(history[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)
    return torch.any(peak_force > float(threshold), dim=-1)


def non_finite_state(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    bulb_asset_cfg: SceneEntityCfg | None = None,
    body_name: str = "flight_base",
) -> torch.Tensor:
    """Fail fast if flight, joint, bulb, or policy-action state has NaN/Inf."""

    robot = env.scene[asset_cfg.name]
    values = [
        *_flight_body_state(env, asset_cfg, body_name),
        _as_torch(robot.data.joint_pos),
        _as_torch(robot.data.joint_vel),
        env.action_manager.action,
    ]
    if bulb_asset_cfg is not None:
        bulb = env.scene[bulb_asset_cfg.name]
        values.extend((_as_torch(bulb.data.joint_pos), _as_torch(bulb.data.joint_vel)))
    finite = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for value in values:
        finite &= torch.isfinite(value).reshape(env.num_envs, -1).all(dim=-1)
    return ~finite


bulb_rotation_success_held = SustainedBulbRotationSuccess
ground_or_ceiling_contact = illegal_contact


__all__ = [
    "SustainedBulbRotationSuccess",
    "attitude_out",
    "bulb_rotation_success",
    "bulb_rotation_success_held",
    "flight_angular_speed_out",
    "flight_linear_speed_out",
    "ground_or_ceiling_contact",
    "height_error_out",
    "horizontal_drift_out",
    "hover_position_out",
    "illegal_contact",
    "non_finite_state",
    "robot_joint_limit",
]
