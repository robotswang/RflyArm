# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms for the Open Drawer-aligned bulb task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.terminations import joint_pos_out_of_limit
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def robot_joint_limit(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Compatibility term for callers that explicitly request a joint limit."""

    return joint_pos_out_of_limit(env, asset_cfg)


def bulb_rotation_success(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
) -> torch.Tensor:
    """Return the physical rotation success condition without grasp gating."""

    bulb = env.scene[asset_cfg.name]
    angle = -bulb.data.joint_pos.torch[:, asset_cfg.joint_ids[0]]
    return angle > float(target_angle_rad)


def bulb_rotated_without_grasp(env: ManagerBasedRLEnv, *args, **kwargs) -> torch.Tensor:
    """Deprecated compatibility term; no explicit grasp state is evaluated."""

    del args, kwargs
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def bulb_reverse_rotation_too_far(env: ManagerBasedRLEnv, *args, **kwargs) -> torch.Tensor:
    """Deprecated compatibility term; the task is time-limit terminated."""

    del args, kwargs
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


# Compatibility names used by older launch files and log parsers.
grasp_held = bulb_rotation_success
bulb_rotated_too_far = bulb_rotated_without_grasp
