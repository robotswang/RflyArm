"""Episode-level metrics for separating true bulb removal from collision success."""

from __future__ import annotations

import torch


def compute_true_success_metrics(
    effective_grasp_history: torch.Tensor,
    bulb_angle_history_rad: torch.Tensor,
    *,
    pre_rotation_angle_deg: float = 1.0,
    success_angle_deg: float = 30.0,
) -> dict[str, float | int]:
    """Summarize whether rotation success happened after a maintained effective grasp.

    Both inputs are expected to have shape ``[num_steps, num_envs]``.  The
    returned ``true_success_rate`` is stricter than the legacy angle-only
    success metric: an environment must form effective grasp before the bulb
    first exceeds ``pre_rotation_angle_deg`` and must keep that grasp through
    the first crossing of ``success_angle_deg``.
    """

    if effective_grasp_history.shape != bulb_angle_history_rad.shape:
        raise ValueError(
            "effective_grasp_history and bulb_angle_history_rad must have the same shape, "
            f"got {effective_grasp_history.shape} and {bulb_angle_history_rad.shape}"
        )
    if effective_grasp_history.ndim != 2:
        raise ValueError(
            "effective_grasp_history and bulb_angle_history_rad must be [num_steps, num_envs] tensors"
        )

    effective_grasp_history = effective_grasp_history.bool()
    num_steps, num_envs = effective_grasp_history.shape
    if num_envs == 0:
        return {
            "num_envs": 0,
            "angle_success_count": 0,
            "true_success_count": 0,
            "effective_grasp_before_1deg_count": 0,
            "effective_grasp_hold_to_30deg_count": 0,
            "false_success_count": 0,
            "angle_success_rate": 0.0,
            "true_success_rate": 0.0,
            "effective_grasp_before_1deg_rate": 0.0,
            "effective_grasp_hold_to_30deg_rate": 0.0,
            "false_success_rate": 0.0,
        }

    device = effective_grasp_history.device
    time_index = torch.arange(num_steps, device=device).unsqueeze(1)
    default_index = torch.full((num_envs,), num_steps, device=device, dtype=torch.long)
    bulb_angle_deg = torch.rad2deg(bulb_angle_history_rad)

    angle_over_pre_rotation = bulb_angle_deg > float(pre_rotation_angle_deg)
    angle_success = bulb_angle_deg > float(success_angle_deg)

    reached_pre_rotation = angle_over_pre_rotation.any(dim=0)
    reached_success = angle_success.any(dim=0)
    first_pre_rotation_index = torch.where(
        reached_pre_rotation,
        angle_over_pre_rotation.to(torch.long).argmax(dim=0),
        default_index,
    )
    first_success_index = torch.where(
        reached_success,
        angle_success.to(torch.long).argmax(dim=0),
        default_index,
    )

    grasped = effective_grasp_history.any(dim=0)
    first_grasp_index = torch.where(
        grasped,
        effective_grasp_history.to(torch.long).argmax(dim=0),
        default_index,
    )

    grasp_before_pre_rotation = reached_pre_rotation & (
        effective_grasp_history & (time_index < first_pre_rotation_index.unsqueeze(0))
    ).any(dim=0)

    hold_segment = (time_index >= first_grasp_index.unsqueeze(0)) & (
        time_index <= first_success_index.unsqueeze(0)
    )
    grasp_held_to_success = (
        grasped
        & reached_success
        & (first_grasp_index < first_success_index)
        & ((~hold_segment) | effective_grasp_history).all(dim=0)
    )

    true_success = grasp_before_pre_rotation & grasp_held_to_success
    false_success = reached_success & ~true_success

    def _count(values: torch.Tensor) -> int:
        return int(values.sum().item())

    def _rate(values: torch.Tensor) -> float:
        return float(values.float().mean().item())

    return {
        "num_envs": int(num_envs),
        "angle_success_count": _count(reached_success),
        "true_success_count": _count(true_success),
        "effective_grasp_before_1deg_count": _count(grasp_before_pre_rotation),
        "effective_grasp_hold_to_30deg_count": _count(grasp_held_to_success),
        "false_success_count": _count(false_success),
        "angle_success_rate": _rate(reached_success),
        "true_success_rate": _rate(true_success),
        "effective_grasp_before_1deg_rate": _rate(grasp_before_pre_rotation),
        "effective_grasp_hold_to_30deg_rate": _rate(grasp_held_to_success),
        "false_success_rate": _rate(false_success),
    }
