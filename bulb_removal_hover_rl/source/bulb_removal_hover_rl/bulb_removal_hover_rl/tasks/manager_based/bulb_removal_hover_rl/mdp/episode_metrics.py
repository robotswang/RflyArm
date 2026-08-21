"""Pure tensor episode metrics for hover and bulb-rotation evaluation."""

from __future__ import annotations

import torch


def compute_true_success_metrics(
    effective_grasp_history: torch.Tensor,
    bulb_angle_history_rad: torch.Tensor,
    hover_stable_history: torch.Tensor | None = None,
    *,
    pre_rotation_angle_deg: float = 1.0,
    success_angle_deg: float = 30.0,
) -> dict[str, float | int]:
    """Separate angle-only success from grasped, stably-hovering success.

    Inputs have shape ``[num_steps, num_envs]``. A true success must establish
    effective grasp before the first meaningful rotation, keep the grasp until
    the first target crossing, and (when supplied) keep stable hover over the
    same interval.
    """

    if effective_grasp_history.shape != bulb_angle_history_rad.shape:
        raise ValueError(
            "effective_grasp_history and bulb_angle_history_rad must have the same shape, "
            f"got {effective_grasp_history.shape} and {bulb_angle_history_rad.shape}"
        )
    if effective_grasp_history.ndim != 2:
        raise ValueError("histories must be [num_steps, num_envs] tensors")
    if hover_stable_history is not None and hover_stable_history.shape != effective_grasp_history.shape:
        raise ValueError(
            "hover_stable_history must match effective_grasp_history, got "
            f"{hover_stable_history.shape} and {effective_grasp_history.shape}"
        )

    effective_grasp_history = effective_grasp_history.bool()
    if hover_stable_history is None:
        hover_stable_history = torch.ones_like(effective_grasp_history)
    else:
        hover_stable_history = hover_stable_history.bool()

    num_steps, num_envs = effective_grasp_history.shape
    empty = {
        "num_envs": int(num_envs),
        "angle_success_count": 0,
        "true_success_count": 0,
        "effective_grasp_before_1deg_count": 0,
        "effective_grasp_hold_to_30deg_count": 0,
        "stable_hover_hold_to_30deg_count": 0,
        "false_success_count": 0,
        "angle_success_rate": 0.0,
        "true_success_rate": 0.0,
        "effective_grasp_before_1deg_rate": 0.0,
        "effective_grasp_hold_to_30deg_rate": 0.0,
        "stable_hover_hold_to_30deg_rate": 0.0,
        "false_success_rate": 0.0,
    }
    if num_steps == 0 or num_envs == 0:
        return empty

    device = effective_grasp_history.device
    time_index = torch.arange(num_steps, device=device).unsqueeze(1)
    default_index = torch.full((num_envs,), num_steps, device=device, dtype=torch.long)
    bulb_angle_deg = torch.rad2deg(bulb_angle_history_rad)

    over_pre_rotation = bulb_angle_deg >= float(pre_rotation_angle_deg)
    over_success = bulb_angle_deg >= float(success_angle_deg)
    reached_pre_rotation = over_pre_rotation.any(dim=0)
    reached_success = over_success.any(dim=0)
    first_pre_rotation_index = torch.where(
        reached_pre_rotation,
        over_pre_rotation.to(torch.long).argmax(dim=0),
        default_index,
    )
    first_success_index = torch.where(
        reached_success,
        over_success.to(torch.long).argmax(dim=0),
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
    valid_interval = grasped & reached_success & (first_grasp_index < first_success_index)
    grasp_held_to_success = valid_interval & ((~hold_segment) | effective_grasp_history).all(dim=0)
    hover_held_to_success = valid_interval & ((~hold_segment) | hover_stable_history).all(dim=0)
    true_success = grasp_before_pre_rotation & grasp_held_to_success & hover_held_to_success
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
        "stable_hover_hold_to_30deg_count": _count(hover_held_to_success),
        "false_success_count": _count(false_success),
        "angle_success_rate": _rate(reached_success),
        "true_success_rate": _rate(true_success),
        "effective_grasp_before_1deg_rate": _rate(grasp_before_pre_rotation),
        "effective_grasp_hold_to_30deg_rate": _rate(grasp_held_to_success),
        "stable_hover_hold_to_30deg_rate": _rate(hover_held_to_success),
        "false_success_rate": _rate(false_success),
    }


def _history_norm(history: torch.Tensor, name: str) -> torch.Tensor:
    if history.ndim == 2:
        return history.abs()
    if history.ndim == 3:
        return torch.linalg.vector_norm(history, dim=-1)
    raise ValueError(f"{name} must have shape [steps, envs] or [steps, envs, dims]")


def compute_hover_metrics(
    position_error_history: torch.Tensor,
    attitude_error_history_rad: torch.Tensor,
    linear_velocity_history: torch.Tensor,
    angular_velocity_history: torch.Tensor,
    *,
    position_threshold_m: float = 0.10,
    attitude_threshold_deg: float = 12.0,
    linear_velocity_threshold_m_s: float = 0.25,
    angular_velocity_threshold_rad_s: float = 0.50,
) -> dict[str, float]:
    """Summarize hover RMS, peaks, and safe-envelope time fraction."""

    shapes = {
        tuple(position_error_history.shape[:2]),
        tuple(attitude_error_history_rad.shape[:2]),
        tuple(linear_velocity_history.shape[:2]),
        tuple(angular_velocity_history.shape[:2]),
    }
    if len(shapes) != 1:
        raise ValueError("all hover histories must share [num_steps, num_envs]")

    position = _history_norm(position_error_history, "position_error_history")
    attitude = _history_norm(attitude_error_history_rad, "attitude_error_history_rad")
    linear_velocity = _history_norm(linear_velocity_history, "linear_velocity_history")
    angular_velocity = _history_norm(angular_velocity_history, "angular_velocity_history")
    if position.numel() == 0:
        return {
            "position_rms_m": 0.0,
            "position_peak_m": 0.0,
            "attitude_rms_deg": 0.0,
            "attitude_peak_deg": 0.0,
            "linear_velocity_rms_m_s": 0.0,
            "angular_velocity_rms_rad_s": 0.0,
            "stable_hover_time_fraction": 0.0,
        }

    stable = (
        (position <= float(position_threshold_m))
        & (attitude <= torch.deg2rad(torch.as_tensor(attitude_threshold_deg, device=attitude.device)))
        & (linear_velocity <= float(linear_velocity_threshold_m_s))
        & (angular_velocity <= float(angular_velocity_threshold_rad_s))
    )

    def _rms(value: torch.Tensor) -> float:
        return float(torch.sqrt(torch.mean(value.square())).item())

    return {
        "position_rms_m": _rms(position),
        "position_peak_m": float(position.max().item()),
        "attitude_rms_deg": float(torch.rad2deg(torch.as_tensor(_rms(attitude))).item()),
        "attitude_peak_deg": float(torch.rad2deg(attitude.max()).item()),
        "linear_velocity_rms_m_s": _rms(linear_velocity),
        "angular_velocity_rms_rad_s": _rms(angular_velocity),
        "stable_hover_time_fraction": float(stable.float().mean().item()),
    }


__all__ = ["compute_hover_metrics", "compute_true_success_metrics"]
