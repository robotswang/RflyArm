# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms for free-flight ceiling-bulb removal."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply

from .observations import geometric_attitude_error

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def _as_torch(value) -> torch.Tensor:
    """Return an Isaac Lab proxy array as a torch tensor."""

    return getattr(value, "torch", value)


def _resolved_joint_ids(asset: Articulation, asset_cfg: SceneEntityCfg) -> list[int]:
    """Resolve a joint selector during manager shape probing and at runtime."""

    if isinstance(asset_cfg.joint_ids, slice):
        if asset_cfg.joint_names is None:
            raise ValueError("An explicit joint selector is required")
        ids, _ = asset.find_joints(asset_cfg.joint_names, preserve_order=asset_cfg.preserve_order)
        return ids
    return list(asset_cfg.joint_ids)


def _frame_index(data, frame_name: str) -> int:
    names = list(data.target_frame_names)
    if frame_name in names:
        return names.index(frame_name)
    candidates = [index for index, name in enumerate(names) if name.startswith(f"{frame_name}_")]
    if len(candidates) == 1:
        return candidates[0]
    raise KeyError(f"Frame {frame_name!r} is not present; available frames: {names}")


def _frame_pose_w(
    env: ManagerBasedRLEnv, sensor_name: str, frame_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    data = env.scene[sensor_name].data
    index = _frame_index(data, frame_name)
    return _as_torch(data.target_pos_w)[:, index], _as_torch(data.target_quat_w)[:, index]


def _tcp_to_bulb_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    tcp_pos, _ = _frame_pose_w(env, "ee_frame", "ee_tcp")
    grasp_pos, _ = _frame_pose_w(env, "bulb_frame", "grasp_ring")
    return grasp_pos - tcp_pos


def _tcp_to_bulb_grasp(env: ManagerBasedRLEnv) -> torch.Tensor:
    """TCP-to-grasp vector expressed in the moving grasp-ring frame."""

    tcp_pos, _ = _frame_pose_w(env, "ee_frame", "ee_tcp")
    grasp_pos, grasp_quat = _frame_pose_w(env, "bulb_frame", "grasp_ring")
    grasp_rotation_w = matrix_from_quat(grasp_quat)
    return torch.einsum("nij,nj->ni", grasp_rotation_w.transpose(-1, -2), grasp_pos - tcp_pos)


def _fingertip_positions_w(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    left_pos, _ = _frame_pose_w(env, "ee_frame", "left_fingertip")
    right_pos, _ = _frame_pose_w(env, "ee_frame", "right_fingertip")
    return left_pos, right_pos


def _screw_angle(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Positive unscrewing angle, in radians."""

    bulb = env.scene[asset_cfg.name]
    joint_id = _resolved_joint_ids(bulb, asset_cfg)[0]
    return -_as_torch(bulb.data.joint_pos)[:, joint_id]


def _flight_body_state(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    body_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    robot = env.scene[asset_cfg.name]
    body_ids, body_names = robot.find_bodies([body_name], preserve_order=True)
    if body_names != [body_name]:
        raise RuntimeError(f"Expected one body named {body_name!r}, got {body_names}")
    body_id = body_ids[0]
    return (
        _as_torch(robot.data.body_pos_w)[:, body_id],
        _as_torch(robot.data.body_quat_w)[:, body_id],
        _as_torch(robot.data.body_lin_vel_w)[:, body_id],
        _as_torch(robot.data.body_ang_vel_w)[:, body_id],
    )


def _hover_reference(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    hover_position: tuple[float, float, float] | None,
    hover_orientation: tuple[float, float, float, float] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene[asset_cfg.name]
    default_root_state = _as_torch(robot.data.default_root_state)
    if hover_position is None:
        # Isaac Lab stores the configured default root pose in each local
        # environment frame, whereas body_pos_w is a world-frame quantity.
        reference_position = default_root_state[:, :3] + _as_torch(env.scene.env_origins)
    else:
        reference_position = torch.as_tensor(
            hover_position, device=env.device, dtype=default_root_state.dtype
        ).unsqueeze(0)
        reference_position = reference_position + _as_torch(env.scene.env_origins)
    if hover_orientation is None:
        reference_orientation = default_root_state[:, 3:7]
    else:
        reference_orientation = torch.as_tensor(
            hover_orientation, device=env.device, dtype=default_root_state.dtype
        ).unsqueeze(0).expand(env.num_envs, -1)
        reference_orientation = reference_orientation / torch.linalg.vector_norm(
            reference_orientation, dim=-1, keepdim=True
        ).clamp_min(1.0e-8)
    return reference_position, reference_orientation


def _tilt_angle(current_quat: torch.Tensor, reference_quat: torch.Tensor) -> torch.Tensor:
    """Roll/pitch error as the angle between current and reference body z axes."""

    z_axis = torch.zeros((current_quat.shape[0], 3), device=current_quat.device, dtype=current_quat.dtype)
    z_axis[:, 2] = 1.0
    current_z = quat_apply(current_quat, z_axis)
    reference_z = quat_apply(reference_quat, z_axis)
    cosine = torch.sum(current_z * reference_z, dim=-1).clamp(-1.0, 1.0)
    return torch.acos(cosine)


def _hover_errors(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    body_name: str,
    hover_position: tuple[float, float, float] | None,
    hover_orientation: tuple[float, float, float, float] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    position, orientation, linear_velocity, angular_velocity = _flight_body_state(
        env, asset_cfg, body_name
    )
    reference_position, reference_orientation = _hover_reference(
        env, asset_cfg, hover_position, hover_orientation
    )
    return (
        position - reference_position,
        geometric_attitude_error(orientation, reference_orientation),
        _tilt_angle(orientation, reference_orientation),
        linear_velocity,
        angular_velocity,
    )


def _hover_stable_mask(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    body_name: str,
    position_threshold: float,
    tilt_threshold: float,
    linear_velocity_threshold: float,
    angular_velocity_threshold: float,
    hover_position: tuple[float, float, float] | None = None,
    hover_orientation: tuple[float, float, float, float] | None = None,
) -> torch.Tensor:
    position_error, _, tilt_error, linear_velocity, angular_velocity = _hover_errors(
        env, asset_cfg, body_name, hover_position, hover_orientation
    )
    return (
        (torch.linalg.vector_norm(position_error, dim=-1) <= float(position_threshold))
        & (tilt_error <= float(tilt_threshold))
        & (torch.linalg.vector_norm(linear_velocity, dim=-1) <= float(linear_velocity_threshold))
        & (torch.linalg.vector_norm(angular_velocity, dim=-1) <= float(angular_velocity_threshold))
    )


def approach_ee_bulb(env: ManagerBasedRLEnv, scale: float) -> torch.Tensor:
    """Reward TCP approach with the fixed-platform exponential kernel."""

    scale_value = float(scale)
    if scale_value <= 0.0:
        raise ValueError(f"approach reward scale must be positive, got {scale_value}")
    distance = torch.linalg.norm(_tcp_to_bulb_w(env), dim=-1)
    return torch.exp(-distance / scale_value)


def _align_ee_bulb_dot(env: ManagerBasedRLEnv) -> torch.Tensor:
    _, tcp_quat = _frame_pose_w(env, "ee_frame", "ee_tcp")
    _, bulb_quat = _frame_pose_w(env, "bulb_frame", "bulb")
    tcp_y_w = matrix_from_quat(tcp_quat)[..., :, 1]
    bulb_z_w = matrix_from_quat(bulb_quat)[..., :, 2]
    return -torch.sum(tcp_y_w * bulb_z_w, dim=-1)


def align_ee_bulb(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward the TCP y axis for opposing the bulb axis."""

    score = torch.clamp(_align_ee_bulb_dot(env), -1.0 + 1.0e-6, 1.0 - 1.0e-6)
    return 1.0 - torch.acos(score) / math.pi


def _fingertip_tcp_x_coordinates(
    env: ManagerBasedRLEnv,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fingertip coordinates about the grasp point along current TCP-local x."""

    left_pos, right_pos = _fingertip_positions_w(env)
    grasp_pos, _ = _frame_pose_w(env, "bulb_frame", "grasp_ring")
    _, tcp_quat = _frame_pose_w(env, "ee_frame", "ee_tcp")
    tcp_x_w = matrix_from_quat(tcp_quat)[..., :, 0]
    left_x = torch.sum((left_pos - grasp_pos) * tcp_x_w, dim=-1)
    right_x = torch.sum((right_pos - grasp_pos) * tcp_x_w, dim=-1)
    return left_x, right_x


def _fingertip_grasp_axis_coordinates(
    env: ManagerBasedRLEnv,
    axis: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed fingertip coordinates along one grasp-ring-local axis.

    Axis 2 is the current asset's target-attached closing-distance axis.  At
    the configured nominal grasp-ring orientation it is parallel to world x,
    so the established 5 mm threshold keeps its physical meaning.  Unlike
    world x, the axis follows the target if its pose changes.  ``axis`` is
    exposed for geometry probes and future assets.
    """

    if axis not in (0, 1, 2):
        raise ValueError(f"grasp-ring axis must be 0, 1, or 2, got {axis}")

    left_pos, right_pos = _fingertip_positions_w(env)
    grasp_pos, grasp_quat = _frame_pose_w(env, "bulb_frame", "grasp_ring")
    grasp_axis_w = matrix_from_quat(grasp_quat)[..., :, axis]
    left_coordinate = torch.sum((left_pos - grasp_pos) * grasp_axis_w, dim=-1)
    right_coordinate = torch.sum((right_pos - grasp_pos) * grasp_axis_w, dim=-1)
    return left_coordinate, right_coordinate


def _fingertip_grasp_axis_distances(
    env: ManagerBasedRLEnv,
    axis: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absolute fingertip distances along one grasp-ring-local axis."""

    left_coordinate, right_coordinate = _fingertip_grasp_axis_coordinates(env, axis)
    return left_coordinate.abs(), right_coordinate.abs()


def _fingertip_world_x_distances(
    env: ManagerBasedRLEnv,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absolute fingertip distances from the grasp point along world x."""

    left_pos, right_pos = _fingertip_positions_w(env)
    grasp_pos, _ = _frame_pose_w(env, "bulb_frame", "grasp_ring")
    return (left_pos[:, 0] - grasp_pos[:, 0]).abs(), (
        right_pos[:, 0] - grasp_pos[:, 0]
    ).abs()


def _graspable_tcp_x_mask(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Ordered enclosure along TCP-local x, already independent of world axes."""

    left_x, right_x = _fingertip_tcp_x_coordinates(env)
    return (left_x < 0.0) & (right_x > 0.0)


def _fingertip_world_x_close_mask(
    env: ManagerBasedRLEnv, threshold: float
) -> torch.Tensor:
    left_distance, right_distance = _fingertip_world_x_distances(env)
    return (left_distance <= float(threshold)) & (right_distance <= float(threshold))


def _gripper_closed_mask(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    closed_threshold: float,
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    joint_pos = _as_torch(robot.data.joint_pos)[:, _resolved_joint_ids(robot, asset_cfg)]
    return torch.all(joint_pos <= float(closed_threshold), dim=-1)


def _grasp_envelope_masks(
    env: ManagerBasedRLEnv,
    distance_threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tcp_close = torch.linalg.norm(_tcp_to_bulb_w(env), dim=-1) <= float(distance_threshold)
    aligned = _align_ee_bulb_dot(env) >= float(align_ee_threshold)
    enclosed = _graspable_tcp_x_mask(env)
    fingertips_close = _fingertip_world_x_close_mask(env, fingertip_world_x_threshold)
    envelope = tcp_close & aligned & enclosed & fingertips_close
    return tcp_close, aligned, enclosed, fingertips_close, envelope


def _effective_grasp_masks(
    env: ManagerBasedRLEnv,
    effective_grasp_threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
    gripper_closed_threshold: float,
    gripper_asset_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tcp_close, aligned, enclosed, fingertips_close, envelope = _grasp_envelope_masks(
        env,
        effective_grasp_threshold,
        align_ee_threshold,
        fingertip_world_x_threshold,
    )
    gripper_closed = _gripper_closed_mask(env, gripper_asset_cfg, gripper_closed_threshold)
    effective_grasp = envelope & gripper_closed
    return tcp_close, aligned, enclosed, fingertips_close, gripper_closed, effective_grasp


def _effective_grasp_mask(
    env: ManagerBasedRLEnv,
    effective_grasp_threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
    gripper_closed_threshold: float,
    gripper_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    return _effective_grasp_masks(
        env,
        effective_grasp_threshold,
        align_ee_threshold,
        fingertip_world_x_threshold,
        gripper_closed_threshold,
        gripper_asset_cfg,
    )[-1]


def align_grasp_around_bulb(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward ordered enclosure along the current TCP-local x axis."""

    return _graspable_tcp_x_mask(env)


def effective_grasp_bulb(
    env: ManagerBasedRLEnv,
    effective_grasp_threshold: float,
    align_ee_threshold: float,
    fingertip_world_x_threshold: float,
    gripper_closed_threshold: float,
    gripper_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Boolean geometric effective-grasp proxy."""

    return _effective_grasp_mask(
        env,
        effective_grasp_threshold,
        align_ee_threshold,
        fingertip_world_x_threshold,
        gripper_closed_threshold,
        gripper_asset_cfg,
    )


def approach_gripper_bulb(env: ManagerBasedRLEnv, offset: float = 0.01) -> torch.Tensor:
    """Reward both fingertips approaching the grasp point along world x."""

    left_distance, right_distance = _fingertip_world_x_distances(env)
    enclosed = _graspable_tcp_x_mask(env).to(left_distance.dtype)
    return enclosed * (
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
    """Reward measured gripper closure only inside the grasp envelope."""

    robot = env.scene[asset_cfg.name]
    gripper_pos = _as_torch(robot.data.joint_pos)[:, _resolved_joint_ids(robot, asset_cfg)]
    envelope = _grasp_envelope_masks(
        env, threshold, align_ee_threshold, fingertip_world_x_threshold
    )[-1]
    return envelope * torch.sum(float(open_joint_pos) - gripper_pos, dim=-1)


def hover_position_error_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    body_name: str = "flight_base",
    hover_position: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """Squared position error from the nominal hover point."""

    position_error = _hover_errors(env, asset_cfg, body_name, hover_position, None)[0]
    return torch.sum(position_error.square(), dim=-1)


def hover_position_error_bounded_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    body_name: str = "flight_base",
    hover_position: tuple[float, float, float] | None = None,
    saturation_distance_m: float = 1.0,
) -> torch.Tensor:
    r"""Locally quadratic position error with a smooth finite far-field limit.

    For squared distance :math:`d^2` and scale :math:`s`, this returns
    :math:`s^2(1-\exp(-d^2/s^2))`.  It matches :math:`d^2` near the hover
    target while remaining bounded by :math:`s^2`, which is important when
    timeout is the task's only termination condition.
    """

    if saturation_distance_m <= 0.0:
        raise ValueError(
            f"saturation_distance_m must be positive, got {saturation_distance_m}"
        )
    position_error = _hover_errors(env, asset_cfg, body_name, hover_position, None)[0]
    # Termination is evaluated before reward computation.  Keep the reward
    # finite on the same step as an invalid PhysX state so RSL-RL can receive
    # the failure penalty and the environment can reset cleanly.
    position_error = torch.nan_to_num(
        position_error,
        nan=0.0,
        posinf=float(saturation_distance_m),
        neginf=-float(saturation_distance_m),
    )
    squared_distance = torch.sum(position_error.square(), dim=-1)
    scale_squared = float(saturation_distance_m) ** 2
    return scale_squared * (1.0 - torch.exp(-squared_distance / scale_squared))


def hover_attitude_error_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    body_name: str = "flight_base",
    hover_orientation: tuple[float, float, float, float] | None = None,
) -> torch.Tensor:
    r"""Global SO(3) attitude cost :math:`\operatorname{tr}(I-R_e)`.

    With :math:`R_e=R_{\mathrm{ref}}^T R`, this equals
    :math:`2(1-\cos\theta)`.  Unlike the squared three-dimensional geometric
    observation error, it remains maximal rather than returning to zero at a
    relative rotation of 180 degrees.
    """

    _, orientation, _, _ = _flight_body_state(env, asset_cfg, body_name)
    _, reference_orientation = _hover_reference(
        env, asset_cfg, None, hover_orientation
    )
    orientation = orientation / torch.linalg.vector_norm(
        orientation, dim=-1, keepdim=True
    ).clamp_min(1.0e-8)
    reference_orientation = reference_orientation / torch.linalg.vector_norm(
        reference_orientation, dim=-1, keepdim=True
    ).clamp_min(1.0e-8)
    reference_rotation = matrix_from_quat(reference_orientation)
    current_rotation = matrix_from_quat(orientation)
    relative_rotation = reference_rotation.transpose(-1, -2) @ current_rotation
    trace = torch.diagonal(relative_rotation, dim1=-2, dim2=-1).sum(dim=-1)
    cost = 3.0 - trace
    return torch.nan_to_num(cost, nan=4.0, posinf=4.0, neginf=0.0).clamp(0.0, 4.0)


def hover_linear_velocity_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    body_name: str = "flight_base",
) -> torch.Tensor:
    """Squared flight-body linear speed."""

    linear_velocity = _flight_body_state(env, asset_cfg, body_name)[2]
    return torch.sum(linear_velocity.square(), dim=-1)


def hover_angular_velocity_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    body_name: str = "flight_base",
) -> torch.Tensor:
    """Squared flight-body angular speed."""

    angular_velocity = _flight_body_state(env, asset_cfg, body_name)[3]
    return torch.sum(angular_velocity.square(), dim=-1)


def selected_action_rate_l2(
    env: ManagerBasedRLEnv,
    action_name: str | None = None,
    normalize: bool = False,
) -> torch.Tensor:
    """Squared action change for all actions or one named action term."""

    current = env.action_manager.action
    previous = env.action_manager.prev_action
    if action_name is None:
        return torch.sum((current - previous).square(), dim=-1)
    if action_name not in env.action_manager.active_terms:
        raise KeyError(
            f"Action term {action_name!r} is not active; available: {env.action_manager.active_terms}"
        )
    term_index = env.action_manager.active_terms.index(action_name)
    start = sum(env.action_manager.action_term_dim[:term_index])
    stop = start + env.action_manager.action_term_dim[term_index]
    delta = current[:, start:stop] - previous[:, start:stop]
    if normalize:
        term = env.action_manager.get_term(action_name)
        if not hasattr(term, "multirotor_dynamics"):
            raise TypeError(
                f"Action term {action_name!r} does not expose multirotor wrench scales"
            )
        scale = term.multirotor_dynamics.wrench_scale.to(
            device=delta.device, dtype=delta.dtype
        )
        delta = delta / scale.clamp_min(1.0e-6)
    return torch.sum(delta.square(), dim=-1)


def manipulation_action_rate_l2(
    env: ManagerBasedRLEnv,
    action_names: tuple[str, ...] = ("arm", "gripper"),
) -> torch.Tensor:
    """Penalize changes in the six manipulation actions only.

    The reference fixed-platform task has a six-dimensional action, so its
    ``action_rate_l2`` term covers only the arm and gripper commands.  The
    free-flight task prepends six rotor commands; including those commands in
    this term would add an unintended rotor-smoothing objective.  Resolve the
    configured action terms by name so the selection remains correct if the
    term ordering changes.
    """

    if isinstance(action_names, str):
        action_names = (action_names,)
    if not action_names:
        raise ValueError("action_names must contain at least one action term")

    current = env.action_manager.action
    previous = env.action_manager.prev_action
    active_terms = env.action_manager.active_terms
    term_dims = env.action_manager.action_term_dim
    deltas = []
    for action_name in action_names:
        if action_name not in active_terms:
            raise KeyError(
                f"Action term {action_name!r} is not active; available: {active_terms}"
            )
        term_index = active_terms.index(action_name)
        start = sum(term_dims[:term_index])
        stop = start + term_dims[term_index]
        deltas.append(current[:, start:stop] - previous[:, start:stop])

    delta = torch.cat(deltas, dim=-1)
    return torch.nan_to_num(
        torch.sum(delta.square(), dim=-1), nan=0.0, posinf=0.0, neginf=0.0
    )


def joint_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Squared velocity of the six README-controlled arm/gripper joints."""

    asset = env.scene[asset_cfg.name]
    velocity = _as_torch(asset.data.joint_vel)[:, _resolved_joint_ids(asset, asset_cfg)]
    return torch.nan_to_num(
        torch.sum(velocity.square(), dim=-1), nan=0.0, posinf=0.0, neginf=0.0
    )


def rotor_allocation_error_l2(
    env: ManagerBasedRLEnv,
    action_name: str = "body_wrench",
    normalize: bool = True,
) -> torch.Tensor:
    """Squared requested-to-allocatable wrench error from the body action term."""

    term = env.action_manager.get_term(action_name)
    error = term.allocation_error
    if normalize:
        scale = getattr(term, "normalization_wrench_scale", term.multirotor_dynamics.wrench_scale)
        scale = scale.to(device=error.device, dtype=error.dtype)
        error = error / scale.clamp_min(1.0e-6)
    return torch.sum(error.square(), dim=-1)


def selected_termination_any(
    env: ManagerBasedRLEnv,
    term_names: tuple[str, ...] | list[str],
) -> torch.Tensor:
    """Return one binary penalty signal if any selected termination fired."""

    if not term_names:
        raise ValueError("term_names must contain at least one termination term")
    terminated = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in term_names:
        terminated |= env.termination_manager.get_term(name)
    return terminated.float()


def undesired_contact_penalty(
    env: ManagerBasedRLEnv,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Count selected bodies whose peak contact force exceeds ``threshold``."""

    sensor = env.scene.sensors[sensor_cfg.name]
    history = _as_torch(sensor.data.net_forces_w_history)
    peak_force = torch.linalg.vector_norm(history[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)
    return (peak_force > float(threshold)).sum(dim=-1)


def contact_force_penalty(
    env: ManagerBasedRLEnv,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Squared excess contact force on selected bodies."""

    sensor = env.scene.sensors[sensor_cfg.name]
    history = _as_torch(sensor.data.net_forces_w_history)
    peak_force = torch.linalg.vector_norm(history[:, :, sensor_cfg.body_ids], dim=-1).amax(dim=1)
    return torch.sum(torch.clamp(peak_force - float(threshold), min=0.0).square(), dim=-1)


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
    rotate_medium = (
        (angle > float(target_angle_rad) * (20.0 / 30.0)).to(angle.dtype)
        * is_effective_grasp
    )
    rotate_hard = (angle > float(target_angle_rad)).to(angle.dtype) * is_effective_grasp
    return rotate_easy + rotate_medium + rotate_hard


class BulbRotationDelta(ManagerTermBase):
    """Reward normalized signed unscrewing rate under an effective grasp."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg = cfg.params["asset_cfg"]
        self.previous_angle = _screw_angle(env, asset_cfg).clone()
        self.max_progress = torch.zeros(env.num_envs, device=env.device)
        self.gated_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.metric_steps = torch.zeros_like(self.gated_steps)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        selected_steps = self.metric_steps[ids]
        if selected_steps.numel() > 0 and bool((selected_steps > 0).any()):
            denominator = selected_steps.clamp_min(1).to(torch.float32)
            log = self._env.extras.setdefault("log", {})
            log["Metrics/Task/max_rotation_progress"] = self.max_progress[ids].mean().item()
            log["Metrics/Task/rotation_gate_time_fraction"] = (
                self.gated_steps[ids].to(torch.float32) / denominator
            ).mean().item()
        asset_cfg = self.cfg.params["asset_cfg"]
        self.previous_angle[ids] = _screw_angle(self._env, asset_cfg)[ids]
        self.max_progress[ids] = 0.0
        self.gated_steps[ids] = 0
        self.metric_steps[ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        gripper_asset_cfg: SceneEntityCfg,
        robot_asset_cfg: SceneEntityCfg | None,
        target_angle_rad: float,
        effective_grasp_threshold: float,
        align_ee_threshold: float,
        fingertip_axial_threshold: float,
        gripper_closed_threshold: float,
        hover_position_threshold: float = 0.10,
        hover_tilt_threshold: float = math.radians(12.0),
        hover_linear_velocity_threshold: float = 0.30,
        hover_angular_velocity_threshold: float = 0.50,
        body_name: str = "flight_base",
        hover_position: tuple[float, float, float] | None = None,
        hover_orientation: tuple[float, float, float, float] | None = None,
        max_increment_rad: float | None = None,
    ) -> torch.Tensor:
        if target_angle_rad <= 0.0:
            raise ValueError("target_angle_rad must be positive")
        angle = torch.nan_to_num(
            _screw_angle(env, asset_cfg), nan=0.0, posinf=0.0, neginf=0.0
        )
        delta = angle - self.previous_angle
        self.previous_angle.copy_(angle)
        if max_increment_rad is not None:
            delta = delta.clamp(-float(max_increment_rad), float(max_increment_rad))

        effective_grasp = _effective_grasp_mask(
            env,
            effective_grasp_threshold,
            align_ee_threshold,
            fingertip_axial_threshold,
            gripper_closed_threshold,
            gripper_asset_cfg,
        )
        if robot_asset_cfg is None:
            gate = effective_grasp
        else:
            gate = effective_grasp & _hover_stable_mask(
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
        self.metric_steps += 1
        self.gated_steps += gate.to(torch.long)
        progress = (angle / float(target_angle_rad)).clamp(0.0, 1.0)
        self.max_progress[:] = torch.maximum(self.max_progress, progress)
        # RewardManager multiplies by step_dt.  Returning a normalized rate
        # makes the integrated contribution equal to normalized angle progress.
        return gate.to(delta.dtype) * delta / (float(target_angle_rad) * float(env.step_dt))


class BulbRotationMilestones(ManagerTermBase):
    """Emit each configured rotation milestone once, at its first crossing."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        thresholds_deg = tuple(float(value) for value in cfg.params["thresholds_deg"])
        bonuses = tuple(float(value) for value in cfg.params["bonuses"])
        if not thresholds_deg or len(thresholds_deg) != len(bonuses):
            raise ValueError("thresholds_deg and bonuses must be non-empty and equally sized")
        if any(value <= 0.0 for value in thresholds_deg):
            raise ValueError("rotation milestone thresholds must be positive")
        if any(current <= previous for previous, current in zip(thresholds_deg, thresholds_deg[1:])):
            raise ValueError("rotation milestone thresholds must be strictly increasing")
        self.thresholds = torch.deg2rad(
            torch.tensor(thresholds_deg, device=env.device, dtype=torch.float32)
        )
        self.bonuses = torch.tensor(bonuses, device=env.device, dtype=torch.float32)
        self.reached = torch.zeros(
            (env.num_envs, len(thresholds_deg)), dtype=torch.bool, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.reached[ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        gripper_asset_cfg: SceneEntityCfg,
        effective_grasp_threshold: float,
        align_ee_threshold: float,
        fingertip_axial_threshold: float,
        gripper_closed_threshold: float,
        thresholds_deg: tuple[float, ...],
        bonuses: tuple[float, ...],
    ) -> torch.Tensor:
        del thresholds_deg, bonuses  # parsed once in __init__
        angle = torch.nan_to_num(
            _screw_angle(env, asset_cfg), nan=0.0, posinf=0.0, neginf=0.0
        )
        now_reached = angle.unsqueeze(-1) >= self.thresholds.unsqueeze(0)
        first_crossing = now_reached & ~self.reached
        self.reached |= now_reached
        effective_grasp = _effective_grasp_mask(
            env,
            effective_grasp_threshold,
            align_ee_threshold,
            fingertip_axial_threshold,
            gripper_closed_threshold,
            gripper_asset_cfg,
        )
        pulse = torch.sum(first_crossing.to(angle.dtype) * self.bonuses, dim=-1)
        # Convert the actual one-step bonus into a rate because RewardManager
        # applies the environment step duration to every reward term.
        return effective_grasp.to(angle.dtype) * pulse / float(env.step_dt)


# Readable aliases for environment configuration and older probes.
bulb_rotation_delta = BulbRotationDelta
collision_penalty = undesired_contact_penalty


__all__ = [
    "BulbRotationBonus",
    "BulbRotationDelta",
    "BulbRotationMilestones",
    "align_ee_bulb",
    "align_grasp_around_bulb",
    "approach_ee_bulb",
    "approach_gripper_bulb",
    "bulb_rotation_bonus",
    "bulb_rotation_delta",
    "collision_penalty",
    "contact_force_penalty",
    "effective_grasp_bulb",
    "grasp_bulb",
    "hover_angular_velocity_l2",
    "hover_attitude_error_l2",
    "hover_linear_velocity_l2",
    "hover_position_error_l2",
    "joint_vel_l2",
    "manipulation_action_rate_l2",
    "multi_stage_rotate",
    "rotor_allocation_error_l2",
    "selected_termination_any",
    "selected_action_rate_l2",
    "undesired_contact_penalty",
]
