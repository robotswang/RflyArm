# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms for the RFlyArm bulb-removal task.

The end-effector and object poses are deliberately obtained from Isaac Lab's
``FrameTransformer`` sensors.  The sensors consume the poses produced by the
PhysX articulation, apply the configured frame offsets, and expose all values
in the world frame.  This keeps the observation path identical in spirit to
the Open Drawer task and avoids a second, hand-written FK implementation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


EE_SENSOR_NAME = "ee_frame"
BULB_SENSOR_NAME = "bulb_frame"
EE_TCP_FRAME = "ee_tcp"
LEFT_FINGERTIP_FRAME = "left_fingertip"
RIGHT_FINGERTIP_FRAME = "right_fingertip"
BULB_FRAME = "bulb"
GRASP_RING_FRAME = "grasp_ring"


def _frame_index(data, frame_name: str) -> int:
    """Resolve a named target frame, including PhysX's duplicate-name suffix."""

    names = list(data.target_frame_names)
    if frame_name in names:
        return names.index(frame_name)
    # When a USD contains duplicate leaf names, the PhysX backend appends a
    # suffix.  Prefer the exact user name, then the deterministic suffixed one.
    candidates = [i for i, name in enumerate(names) if name.startswith(f"{frame_name}_")]
    if len(candidates) == 1:
        return candidates[0]
    raise KeyError(f"Frame {frame_name!r} is not present; available frames: {names}")


def frame_pose_w(env: ManagerBasedRLEnv, sensor_name: str, frame_name: str):
    """Return ``(position, quaternion)`` for a named FrameTransformer target."""

    data = env.scene[sensor_name].data
    index = _frame_index(data, frame_name)
    return data.target_pos_w.torch[:, index], data.target_quat_w.torch[:, index]


def frame_source_pose_w(env: ManagerBasedRLEnv, sensor_name: str):
    """Return the source-frame pose of a FrameTransformer in world coordinates."""

    data = env.scene[sensor_name].data
    return data.source_pos_w.torch, data.source_quat_w.torch


def _resolved_joint_ids(asset: Articulation, asset_cfg: SceneEntityCfg) -> list[int]:
    """Resolve selectors during manager shape probing and at runtime."""

    if isinstance(asset_cfg.joint_ids, slice):
        if asset_cfg.joint_names is None:
            raise ValueError("An explicit joint selector is required for this term")
        ids, _ = asset.find_joints(asset_cfg.joint_names, preserve_order=asset_cfg.preserve_order)
        return ids
    return list(asset_cfg.joint_ids)


def joint_pos(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    relative_to_default: bool = False,
) -> torch.Tensor:
    """Selected joint positions, optionally relative to articulation defaults."""

    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolved_joint_ids(asset, asset_cfg)
    position = asset.data.joint_pos.torch[:, ids]
    if relative_to_default:
        position = position - asset.data.default_joint_pos.torch[:, ids]
    return position


def joint_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Selected joint velocities in the configured order."""

    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_vel.torch[:, _resolved_joint_ids(asset, asset_cfg)]


def joint_pos_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Selected joint positions relative to the articulation defaults."""

    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolved_joint_ids(asset, asset_cfg)
    return asset.data.joint_pos.torch[:, ids] - asset.data.default_joint_pos.torch[:, ids]


def joint_vel_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Selected joint velocities relative to the articulation defaults."""

    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolved_joint_ids(asset, asset_cfg)
    return asset.data.joint_vel.torch[:, ids] - asset.data.default_joint_vel.torch[:, ids]


def gripper_opening(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    closed_joint_pos: float = -0.5,
    open_joint_pos: float = 0.5,
) -> torch.Tensor:
    """Logical gripper opening in ``[0, 1]`` (0 closed, 1 open)."""

    asset: Articulation = env.scene[asset_cfg.name]
    position = asset.data.joint_pos.torch[:, _resolved_joint_ids(asset, asset_cfg)]
    span = max(float(open_joint_pos - closed_joint_pos), 1.0e-6)
    return torch.clamp((position - closed_joint_pos) / span, 0.0, 1.0)


def binary_gripper_command(env: ManagerBasedEnv, action_name: str = "gripper") -> torch.Tensor:
    """Return the executed binary gripper command (0=close, 1=open)."""

    try:
        term = env.action_manager.get_term(action_name)
        commanded_open = getattr(term, "commanded_open", None)
        if commanded_open is not None:
            command = commanded_open.to(dtype=term.raw_actions.dtype)
            return command.unsqueeze(-1)
        raw_action = term.raw_actions[:, 0]
    except (AttributeError, KeyError, IndexError):
        raw_action = torch.zeros(int(getattr(env, "num_envs", 1)), device=getattr(env, "device", "cpu"))
    command = (raw_action >= 0.0).to(dtype=raw_action.dtype)
    episode_length = getattr(env, "episode_length_buf", None)
    if episode_length is not None:
        command = torch.where(episode_length == 0, torch.ones_like(command), command)
    return command.unsqueeze(-1)


def tcp_position_w(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg | None = None,
    tcp_offset: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """TCP position from the ``ee_frame`` FrameTransformer (world frame)."""

    del robot_cfg, tcp_offset  # retained for compatibility with old configs
    return frame_pose_w(env, EE_SENSOR_NAME, EE_TCP_FRAME)[0]


def left_fingertip_position_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Left gripper endpoint position from the ``ee_frame`` sensor."""

    return frame_pose_w(env, EE_SENSOR_NAME, LEFT_FINGERTIP_FRAME)[0]


def right_fingertip_position_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Right gripper endpoint position from the ``ee_frame`` sensor."""

    return frame_pose_w(env, EE_SENSOR_NAME, RIGHT_FINGERTIP_FRAME)[0]


def fingertip_positions_w(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the independent ``(left, right)`` gripper endpoint positions."""

    return left_fingertip_position_w(env), right_fingertip_position_w(env)


def bulb_position_w(
    env: ManagerBasedRLEnv,
    bulb_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Bulb target position from the ``bulb_frame`` FrameTransformer."""

    del bulb_cfg
    return frame_pose_w(env, BULB_SENSOR_NAME, BULB_FRAME)[0]


def bulb_grasp_position_w(
    env: ManagerBasedRLEnv,
    bulb_cfg: SceneEntityCfg | None = None,
    grasp_offset: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """Nominal grasp-ring position from the ``bulb_frame`` sensor."""

    del bulb_cfg, grasp_offset
    return frame_pose_w(env, BULB_SENSOR_NAME, GRASP_RING_FRAME)[0]


def tcp_to_bulb(env: ManagerBasedRLEnv) -> torch.Tensor:
    """World-frame vector from the TCP to the nominal bulb grasp frame.

    All pose computation comes from the two FrameTransformer sensors.
    """

    return bulb_grasp_position_w(env) - tcp_position_w(env)


def bulb_rotation_progress(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
) -> torch.Tensor:
    """Normalized positive unscrewing progress from the screw joint."""

    if target_angle_rad <= 0.0:
        raise ValueError("target_angle_rad must be positive")
    bulb: Articulation = env.scene[asset_cfg.name]
    angle = bulb.data.joint_pos.torch[:, _resolved_joint_ids(bulb, asset_cfg)[0]]
    return torch.clamp(-angle / float(target_angle_rad), 0.0, 1.0).unsqueeze(-1)


def bulb_rotation_velocity(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Signed unscrewing angular velocity in rad/s."""

    bulb: Articulation = env.scene[asset_cfg.name]
    return (-bulb.data.joint_vel.torch[:, _resolved_joint_ids(bulb, asset_cfg)[0]]).unsqueeze(-1)


def bulb_task_state(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
) -> dict[str, torch.Tensor]:
    """Stateless task state retained for compatibility with old integrations."""

    bulb: Articulation = env.scene[asset_cfg.name]
    ids = _resolved_joint_ids(bulb, asset_cfg)
    angle = bulb.data.joint_pos.torch[:, ids[0]]
    velocity = bulb.data.joint_vel.torch[:, ids[0]]
    progress = torch.clamp(-angle / float(target_angle_rad), 0.0, 1.0)
    return {
        "bulb_angle": angle,
        "bulb_velocity": velocity,
        "bulb_progress": progress,
        "success": -angle > float(target_angle_rad),
        "tcp_distance": torch.linalg.norm(tcp_to_bulb(env), dim=-1),
    }


def bulb_task_features(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_angle_rad: float) -> torch.Tensor:
    """Compact stateless features useful to legacy policies."""

    opening = env.scene["robot"].data.joint_pos.torch[:, 0:1] * 0.0
    # Resolve the master gripper by name when this compatibility helper is used.
    robot = env.scene["robot"]
    ids, _ = robot.find_joints("gripper_joint_r1", preserve_order=True)
    opening = torch.clamp((robot.data.joint_pos.torch[:, ids[0]] + 0.5), 0.0, 1.0)
    state = bulb_task_state(env, asset_cfg, target_angle_rad)
    return torch.stack(
        (
            binary_gripper_command(env).squeeze(-1),
            opening,
            state["tcp_distance"],
            state["bulb_progress"],
        ),
        dim=-1,
    )


def grasp_features(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_angle_rad: float) -> torch.Tensor:
    """Backward-compatible alias for stateless task features."""

    return bulb_task_features(env, asset_cfg, target_angle_rad)


def grasp_hold_features(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_angle_rad: float) -> torch.Tensor:
    """Backward-compatible alias for :func:`bulb_task_features`."""

    return bulb_task_features(env, asset_cfg, target_angle_rad)


def reset_bulb_task_state(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None = None) -> None:
    """Compatibility no-op; the Open Drawer-style task has no grasp cache."""

    del env, env_ids


reset_grasp_task_state = reset_bulb_task_state
