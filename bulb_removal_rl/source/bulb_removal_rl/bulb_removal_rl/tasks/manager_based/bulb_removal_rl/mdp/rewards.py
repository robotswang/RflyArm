# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Open Drawer-style reward terms for the 30-degree bulb task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat

from .observations import (
    _resolved_joint_ids,
    bulb_grasp_position_w,
    fingertip_positions_w,
    frame_pose_w,
    tcp_to_bulb,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _screw_angle(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the signed positive-direction unscrewing angle ``-q`` in radians."""

    bulb = env.scene[asset_cfg.name]
    return -bulb.data.joint_pos.torch[:, _resolved_joint_ids(bulb, asset_cfg)[0]]


def approach_ee_bulb(env: ManagerBasedRLEnv, scale: float) -> torch.Tensor:
    r"""Reward the TCP for approaching the bulb grasp point.

    This uses a simple exponential distance kernel:

    .. math::

        d = \lVert p_{TCP} - p_{grasp} \rVert_2, \qquad
        r(d) = \exp(-d / scale).

    The approach reward is continuous and independent of the hard TCP
    distance threshold used by the effective-envelope and effective-grasp
    gates.

    Args:
        env: Manager-based bulb-removal environment.
        scale: Exponential distance scale in meters; must be positive.
    """

    scale_value = float(scale)
    if scale_value <= 0.0:
        raise ValueError(f"approach reward scale must be positive, got {scale_value}")

    distance = torch.linalg.norm(tcp_to_bulb(env), dim=-1)
    return torch.exp(-distance / scale_value)


def _align_ee_bulb_dot(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the raw TCP-y/opposing-bulb-z alignment dot product."""

    ee_quat = frame_pose_w(env, "ee_frame", "ee_tcp")[1]
    bulb_quat = frame_pose_w(env, "bulb_frame", "bulb")[1]
    ee_mat = matrix_from_quat(ee_quat)
    bulb_mat = matrix_from_quat(bulb_quat)

    tcp_y = ee_mat[..., :, 1]
    bulb_z = bulb_mat[..., :, 2]
    return -torch.sum(tcp_y * bulb_z, dim=-1)


def align_ee_bulb(env: ManagerBasedRLEnv) -> torch.Tensor:
    r"""Reward the TCP y-axis for opposing the bulb z-axis.

    .. math::

        s = -\mathbf{y}_{\mathrm{TCP}}^\top \mathbf{z}_{\mathrm{bulb}}, \qquad
        r = 1 - \frac{\arccos(s)}{\pi}

    This maps the pose mismatch angle linearly to ``[0, 1]`` and keeps a
    non-vanishing angular slope across the full ``[0^\circ, 180^\circ]`` range.
    """

    score = _align_ee_bulb_dot(env)
    score = torch.clamp(score, -1.0 + 1e-6, 1.0 - 1e-6)
    return 1.0 - torch.acos(score) / math.pi


def _graspable_tcp_x_mask(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the ordered left-negative/right-positive TCP-x enclosure mask.

    The validated ``remove_bulb.py`` grasp pose places the left fingertip on
    the negative side of TCP local x and the right fingertip on the positive
    side.  Keeping the side labels in the gate prevents the mirror-image
    configuration from receiving an enclosure bonus.
    """

    left_pos, right_pos = fingertip_positions_w(env)
    grasp_pos = bulb_grasp_position_w(env)
    tcp_quat = frame_pose_w(env, "ee_frame", "ee_tcp")[1]
    tcp_x_w = matrix_from_quat(tcp_quat)[..., :, 0]
    left_x = torch.sum((left_pos - grasp_pos) * tcp_x_w, dim=-1)
    right_x = torch.sum((right_pos - grasp_pos) * tcp_x_w, dim=-1)
    return (left_x < 0.0) & (right_x > 0.0)


def _gripper_closed_mask(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    closed_threshold: float,
) -> torch.Tensor:
    """Return whether the selected driven gripper joint is beyond the closure gate."""

    robot = env.scene[asset_cfg.name]
    gripper_joint_pos = robot.data.joint_pos.torch[:, _resolved_joint_ids(robot, asset_cfg)]
    return torch.all(gripper_joint_pos <= float(closed_threshold), dim=-1)


def _fingertip_world_x_close_mask(env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
    """Return whether both fingertips are close to the grasp point along world x."""

    left_pos, right_pos = fingertip_positions_w(env)
    grasp_pos = bulb_grasp_position_w(env)
    left_world_x_distance = torch.abs(left_pos[:, 0] - grasp_pos[:, 0])
    right_world_x_distance = torch.abs(right_pos[:, 0] - grasp_pos[:, 0])
    return (left_world_x_distance <= float(threshold)) & (
        right_world_x_distance <= float(threshold)
    )


def _grasp_envelope_masks(
    env: ManagerBasedRLEnv,
    distance_threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the four grasp-envelope sub-gates and their conjunction."""

    distance = torch.linalg.norm(tcp_to_bulb(env), dim=-1)
    tcp_close = distance <= float(distance_threshold)
    align_ee_ok = _align_ee_bulb_dot(env) >= float(align_ee_threshold)
    fingertip_enclosed = _graspable_tcp_x_mask(env)
    fingertip_close = _fingertip_world_x_close_mask(env, fingertip_world_x_threshold)
    envelope = tcp_close & align_ee_ok & fingertip_enclosed & fingertip_close
    return tcp_close, align_ee_ok, fingertip_enclosed, fingertip_close, envelope


def _effective_grasp_mask(
    env: ManagerBasedRLEnv,
    effective_grasp_threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
    gripper_closed_threshold: float,
    gripper_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return the full effective-grasp proxy used by the rotation gate."""

    *_, effective_grasp = _effective_grasp_masks(
        env,
        effective_grasp_threshold,
        align_ee_threshold,
        fingertip_world_x_threshold,
        gripper_closed_threshold,
        gripper_asset_cfg,
    )
    return effective_grasp


def _effective_grasp_masks(
    env: ManagerBasedRLEnv,
    effective_grasp_threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
    gripper_closed_threshold: float,
    gripper_asset_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return each effective-grasp sub-gate plus their conjunction."""

    tcp_close, align_ee_ok, fingertip_enclosed, fingertip_close, envelope = (
        _grasp_envelope_masks(
            env,
            effective_grasp_threshold,
            align_ee_threshold,
            fingertip_world_x_threshold,
        )
    )
    gripper_closed = _gripper_closed_mask(env, gripper_asset_cfg, gripper_closed_threshold)
    effective_grasp = envelope & gripper_closed
    return (
        tcp_close,
        align_ee_ok,
        fingertip_enclosed,
        fingertip_close,
        gripper_closed,
        effective_grasp,
    )


def align_grasp_around_bulb(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Open Drawer-style bonus for the ordered TCP-x bulb enclosure."""

    return _graspable_tcp_x_mask(env)


def effective_grasp_bulb(
    env: ManagerBasedRLEnv,
    effective_grasp_threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
    gripper_closed_threshold: float,
    gripper_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Boolean effective-grasp proxy used to gate high-value rotation rewards."""

    return _effective_grasp_mask(
        env,
        effective_grasp_threshold,
        align_ee_threshold,
        fingertip_world_x_threshold,
        gripper_closed_threshold,
        gripper_asset_cfg,
    )


def approach_gripper_bulb(env: ManagerBasedRLEnv, offset: float = 0.01) -> torch.Tensor:
    """Reward both fingertips approaching the grasp point along world x.

    As in Open Drawer, the distance reward is enabled only while the target is
    between the two fingertips in the validated left-negative/right-positive
    order.  Enclosure is evaluated along TCP local x, while the requested
    approach distance remains measured along world x.
    """

    left_pos, right_pos = fingertip_positions_w(env)
    grasp_pos = bulb_grasp_position_w(env)
    left_distance = torch.abs(left_pos[:, 0] - grasp_pos[:, 0])
    right_distance = torch.abs(right_pos[:, 0] - grasp_pos[:, 0])
    is_graspable = _graspable_tcp_x_mask(env).to(left_distance.dtype)
    return is_graspable * (
        (float(offset) - left_distance) + (float(offset) - right_distance)
    )


def grasp_bulb(
    env: ManagerBasedRLEnv,
    threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
    open_joint_pos: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward measured gripper-joint closure only inside the grasp envelope.

    The configured RFlyArm selector resolves the sole driven master gripper
    joint.  Keeping the summation matches Open Drawer's closure formula while
    avoiding cancellation between signed mimic-joint coordinates.
    """

    robot = env.scene[asset_cfg.name]
    gripper_joint_pos = robot.data.joint_pos.torch[:, _resolved_joint_ids(robot, asset_cfg)]
    *_, envelope = _grasp_envelope_masks(
        env,
        threshold,
        align_ee_threshold,
        fingertip_world_x_threshold,
    )
    return envelope * torch.sum(float(open_joint_pos) - gripper_joint_pos, dim=-1)


class BulbRotationBonus(ManagerTermBase):
    """Reward bulb angle and track seven compact episode-level task metrics."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._track_metrics = cfg.params.get("success_threshold") is not None
        if self._track_metrics:
            self.metric_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            self.tcp_close_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            self.pose_aligned_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            self.fingertips_enclosed_steps = torch.zeros(
                env.num_envs, dtype=torch.long, device=env.device
            )
            self.fingertips_world_x_close_steps = torch.zeros(
                env.num_envs, dtype=torch.long, device=env.device
            )
            self.envelope_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            self.effective_grasp_steps = torch.zeros(
                env.num_envs, dtype=torch.long, device=env.device
            )
            self.max_rotation_progress = torch.zeros(
                env.num_envs, dtype=torch.float32, device=env.device
            )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        if self._track_metrics:
            selected_steps = self.metric_steps[env_ids]
            if selected_steps.numel() > 0:
                denominator = selected_steps.clamp_min(1).to(torch.float32)
                has_steps = selected_steps > 0
                tcp_close_fraction = torch.where(
                    has_steps,
                    self.tcp_close_steps[env_ids].to(torch.float32) / denominator,
                    torch.zeros_like(denominator),
                )
                pose_aligned_fraction = torch.where(
                    has_steps,
                    self.pose_aligned_steps[env_ids].to(torch.float32) / denominator,
                    torch.zeros_like(denominator),
                )
                fingertips_enclosed_fraction = torch.where(
                    has_steps,
                    self.fingertips_enclosed_steps[env_ids].to(torch.float32) / denominator,
                    torch.zeros_like(denominator),
                )
                fingertips_world_x_close_fraction = torch.where(
                    has_steps,
                    self.fingertips_world_x_close_steps[env_ids].to(torch.float32) / denominator,
                    torch.zeros_like(denominator),
                )
                envelope_fraction = torch.where(
                    has_steps,
                    self.envelope_steps[env_ids].to(torch.float32) / denominator,
                    torch.zeros_like(denominator),
                )
                effective_grasp_fraction = torch.where(
                    has_steps,
                    self.effective_grasp_steps[env_ids].to(torch.float32) / denominator,
                    torch.zeros_like(denominator),
                )
                # All six grasp metrics accumulate inside ``__call__``, but
                # ``RewardManager`` skips any term whose weight is 0.0 -- the
                # func is never invoked, so ``metric_steps`` stays 0 while
                # ``reset`` still fires.  Writing the ``torch.where`` zeros
                # would report 0.000 for every gate and disguise dead
                # instrumentation as a total policy failure (this is what
                # happened in run 2026-08-14_23-54-12).  Skip the log entirely
                # instead, so the metrics show a visible gap.
                if bool(has_steps.any()):
                    log = self._env.extras.setdefault("log", {})
                    log["Metrics/Grasp/tcp_close_time_fraction"] = (
                        tcp_close_fraction.mean().item()
                    )
                    log["Metrics/Grasp/pose_aligned_time_fraction"] = (
                        pose_aligned_fraction.mean().item()
                    )
                    log["Metrics/Grasp/fingertips_enclosed_time_fraction"] = (
                        fingertips_enclosed_fraction.mean().item()
                    )
                    log["Metrics/Grasp/fingertips_world_x_close_time_fraction"] = (
                        fingertips_world_x_close_fraction.mean().item()
                    )
                    log["Metrics/Grasp/envelope_time_fraction"] = (
                        envelope_fraction.mean().item()
                    )
                    log["Metrics/Grasp/effective_grasp_time_fraction"] = (
                        effective_grasp_fraction.mean().item()
                    )
                    log["Metrics/Progress/max_rotation_progress"] = (
                        self.max_rotation_progress[env_ids].mean().item()
                    )
            self.metric_steps[env_ids] = 0
            self.tcp_close_steps[env_ids] = 0
            self.pose_aligned_steps[env_ids] = 0
            self.fingertips_enclosed_steps[env_ids] = 0
            self.fingertips_world_x_close_steps[env_ids] = 0
            self.envelope_steps[env_ids] = 0
            self.effective_grasp_steps[env_ids] = 0
            self.max_rotation_progress[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        gripper_asset_cfg: SceneEntityCfg,
        effective_grasp_threshold: float,
        align_ee_threshold: float,
        fingertip_world_x_threshold: float,
        gripper_closed_threshold: float,
        success_threshold: float | None = None,
    ) -> torch.Tensor:
        angle = _screw_angle(env, asset_cfg)
        (
            tcp_close,
            align_ee_ok,
            fingertip_enclosed,
            fingertip_close,
            gripper_closed,
            effective_grasp,
        ) = _effective_grasp_masks(
            env,
            effective_grasp_threshold,
            align_ee_threshold,
            fingertip_world_x_threshold,
            gripper_closed_threshold,
            gripper_asset_cfg,
        )
        is_effective_grasp = effective_grasp.to(angle.dtype)
        if success_threshold is not None:
            envelope = tcp_close & align_ee_ok & fingertip_enclosed & fingertip_close
            self.metric_steps += 1
            self.tcp_close_steps += tcp_close.to(torch.long)
            self.pose_aligned_steps += align_ee_ok.to(torch.long)
            self.fingertips_enclosed_steps += fingertip_enclosed.to(torch.long)
            self.fingertips_world_x_close_steps += fingertip_close.to(torch.long)
            self.envelope_steps += envelope.to(torch.long)
            self.effective_grasp_steps += effective_grasp.to(torch.long)
            rotation_progress = torch.clamp(angle / float(success_threshold), 0.0, 1.0)
            self.max_rotation_progress[:] = torch.maximum(
                self.max_rotation_progress,
                rotation_progress.to(self.max_rotation_progress.dtype),
            )
        return is_effective_grasp * angle


bulb_rotation_bonus = BulbRotationBonus


def multi_stage_rotate(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    gripper_asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
    effective_grasp_threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
    gripper_closed_threshold: float,
) -> torch.Tensor:
    """Open Drawer-style milestones with the full effective-grasp gate on every stage."""

    angle = _screw_angle(env, asset_cfg)
    is_effective_grasp = _effective_grasp_mask(
        env,
        effective_grasp_threshold,
        align_ee_threshold,
        fingertip_world_x_threshold,
        gripper_closed_threshold,
        gripper_asset_cfg,
    ).to(angle.dtype)

    rotate_easy = (
        (angle > float(target_angle_rad) * (1.0 / 30.0)).to(angle.dtype)
        * 0.5
        * is_effective_grasp
    )
    rotate_medium = (angle > float(target_angle_rad) * (20.0 / 30.0)).to(angle.dtype) * is_effective_grasp
    rotate_hard = (angle > float(target_angle_rad)).to(angle.dtype) * is_effective_grasp
    return rotate_easy + rotate_medium + rotate_hard
