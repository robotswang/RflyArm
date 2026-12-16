# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Batched reward kernels. Frame selection and grasp criteria remain task-specific."""

import math

import torch


def approach_reward(displacement: torch.Tensor, scale: float) -> torch.Tensor:
    """Exponential kernel over the TCP-to-grasp distance."""
    scale = float(scale)
    if scale <= 0.0:
        raise ValueError(f"approach reward scale must be positive, got {scale}")
    return torch.exp(-torch.linalg.norm(displacement, dim=-1) / scale)


def alignment_reward(opposing_dot: torch.Tensor) -> torch.Tensor:
    """Map opposing-axis alignment to a linear angular score."""
    score = torch.clamp(opposing_dot, -1.0 + 1e-6, 1.0 - 1e-6)
    return 1.0 - torch.acos(score) / math.pi


def rotation_milestones(
    angle: torch.Tensor, is_effective_grasp: torch.Tensor, target_angle_rad: float
) -> torch.Tensor:
    """Cumulative milestones at strictly more than 1, 20 and 30 degrees for a 30-degree target."""
    target = float(target_angle_rad)
    grasp = is_effective_grasp.to(angle.dtype)
    easy = (angle > target * (1.0 / 30.0)).to(angle.dtype) * 0.5 * grasp
    medium = (angle > target * (20.0 / 30.0)).to(angle.dtype) * grasp
    hard = (angle > target).to(angle.dtype) * grasp
    return easy + medium + hard
