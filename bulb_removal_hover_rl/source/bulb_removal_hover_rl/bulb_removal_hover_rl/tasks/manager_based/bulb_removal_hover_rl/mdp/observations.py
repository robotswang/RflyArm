"""Observations for free-flight RFlyArm bulb removal."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse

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


def _as_torch(array, device: str | torch.device | None = None) -> torch.Tensor:
    value = getattr(array, "torch", array)
    if torch.is_tensor(value):
        return value if device is None else value.to(device=device)
    return torch.as_tensor(value, device=device)


def _frame_index(data, frame_name: str) -> int:
    """Resolve a named target frame, including PhysX duplicate-name suffixes."""

    names = list(data.target_frame_names)
    if frame_name in names:
        return names.index(frame_name)
    candidates = [index for index, name in enumerate(names) if name.startswith(f"{frame_name}_")]
    if len(candidates) == 1:
        return candidates[0]
    raise KeyError(f"Frame {frame_name!r} is not present; available frames: {names}")


def frame_pose_w(env: ManagerBasedRLEnv, sensor_name: str, frame_name: str):
    """Return a named FrameTransformer target pose in the world frame."""

    data = env.scene[sensor_name].data
    index = _frame_index(data, frame_name)
    return _as_torch(data.target_pos_w)[:, index], _as_torch(data.target_quat_w)[:, index]


def frame_source_pose_w(env: ManagerBasedRLEnv, sensor_name: str):
    """Return a FrameTransformer source pose in the world frame."""

    data = env.scene[sensor_name].data
    return _as_torch(data.source_pos_w), _as_torch(data.source_quat_w)


def _resolved_joint_ids(asset: Articulation, asset_cfg: SceneEntityCfg) -> list[int]:
    if isinstance(asset_cfg.joint_ids, slice):
        if asset_cfg.joint_names is None:
            raise ValueError("An explicit joint selector is required for this observation")
        ids, _ = asset.find_joints(asset_cfg.joint_names, preserve_order=asset_cfg.preserve_order)
        return ids
    return list(asset_cfg.joint_ids)


def _single_body_id(asset: Articulation, asset_cfg: SceneEntityCfg) -> int:
    if isinstance(asset_cfg.body_ids, slice):
        if asset_cfg.body_names is None:
            raise ValueError("An explicit flight-base body selector is required")
        ids, names = asset.find_bodies(asset_cfg.body_names, preserve_order=asset_cfg.preserve_order)
    else:
        ids = list(asset_cfg.body_ids)
        names = asset_cfg.body_names
    if len(ids) != 1:
        raise ValueError(f"Exactly one flight-base body is required, got ids={ids}, names={names}")
    return int(ids[0])


def _reference_pose_w(
    env: ManagerBasedRLEnv,
    reference_pos: tuple[float, float, float],
    reference_quat: tuple[float, float, float, float],
    reference_is_env_local: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    position = torch.tensor(reference_pos, device=env.device, dtype=torch.float32).view(1, 3)
    position = position.expand(env.num_envs, -1)
    if reference_is_env_local:
        position = position + _as_torch(env.scene.env_origins, env.device)

    quaternion = torch.tensor(reference_quat, device=env.device, dtype=torch.float32).view(1, 4)
    quaternion = quaternion.expand(env.num_envs, -1)
    quaternion = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1.0e-8)
    return position, quaternion


def _flight_base_state_w(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    asset: Articulation = env.scene[asset_cfg.name]
    body_id = _single_body_id(asset, asset_cfg)
    return (
        _as_torch(asset.data.body_pos_w)[:, body_id],
        _as_torch(asset.data.body_quat_w)[:, body_id],
        _as_torch(asset.data.body_lin_vel_w)[:, body_id],
        _as_torch(asset.data.body_ang_vel_w)[:, body_id],
    )


def flight_base_position_error(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    reference_pos: tuple[float, float, float],
    reference_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    reference_is_env_local: bool = True,
) -> torch.Tensor:
    """Reference-minus-current position expressed in the reference frame."""

    base_pos_w, _, _, _ = _flight_base_state_w(env, asset_cfg)
    reference_pos_w, reference_quat_w = _reference_pose_w(
        env, reference_pos, reference_quat, reference_is_env_local
    )
    return quat_apply_inverse(reference_quat_w, reference_pos_w - base_pos_w)


def geometric_attitude_error(
    current_quat: torch.Tensor, reference_quat: torch.Tensor
) -> torch.Tensor:
    r"""Return the 3-D geometric error ``0.5 vee(R_ref.T R - R.T R_ref)``."""

    current_quat = current_quat / torch.linalg.vector_norm(
        current_quat, dim=-1, keepdim=True
    ).clamp_min(1.0e-8)
    reference_quat = reference_quat / torch.linalg.vector_norm(
        reference_quat, dim=-1, keepdim=True
    ).clamp_min(1.0e-8)
    relative_rotation = matrix_from_quat(reference_quat).transpose(-1, -2) @ matrix_from_quat(
        current_quat
    )
    skew = 0.5 * (relative_rotation - relative_rotation.transpose(-1, -2))
    return torch.stack((skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]), dim=-1)


def flight_base_attitude_error(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    reference_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> torch.Tensor:
    r"""Three-dimensional geometric orientation error.

    This implements
    :math:`e_R=\frac12(R_r^T R-R^T R_r)^\vee`, avoiding Euler-angle
    discontinuities while retaining roll, pitch, and yaw error.
    """

    _, base_quat_w, _, _ = _flight_base_state_w(env, asset_cfg)
    _, reference_quat_w = _reference_pose_w(env, (0.0, 0.0, 0.0), reference_quat, False)
    return geometric_attitude_error(base_quat_w, reference_quat_w)


def flight_base_linear_velocity_reference(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    reference_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> torch.Tensor:
    """Flight-base COM linear velocity expressed in the reference frame."""

    _, _, linear_velocity_w, _ = _flight_base_state_w(env, asset_cfg)
    _, reference_quat_w = _reference_pose_w(env, (0.0, 0.0, 0.0), reference_quat, False)
    return quat_apply_inverse(reference_quat_w, linear_velocity_w)


def flight_base_angular_velocity_body(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Flight-base COM angular velocity expressed in the current body frame."""

    _, base_quat_w, _, angular_velocity_w = _flight_base_state_w(env, asset_cfg)
    return quat_apply_inverse(base_quat_w, angular_velocity_w)


def flight_base_state(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    reference_pos: tuple[float, float, float],
    reference_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    reference_is_env_local: bool = True,
) -> torch.Tensor:
    """Concatenate the four agreed flight observations into 12 dimensions."""

    return torch.cat(
        (
            flight_base_position_error(
                env, asset_cfg, reference_pos, reference_quat, reference_is_env_local
            ),
            flight_base_attitude_error(env, asset_cfg, reference_quat),
            flight_base_linear_velocity_reference(env, asset_cfg, reference_quat),
            flight_base_angular_velocity_body(env, asset_cfg),
        ),
        dim=-1,
    )


def flight_base_state_body(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    reference_pos: tuple[float, float, float],
    reference_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    reference_is_env_local: bool = True,
) -> torch.Tensor:
    """Return the 12-D flight state exposed to the manipulation policy.

    The state is ordered as target-relative position, three-dimensional
    geometric attitude error, body-frame linear velocity, and body-frame
    angular velocity.  It deliberately omits quaternion, rotor thrust, and
    internal flight-controller state; the six-dimensional previous PPO action
    is supplied separately.
    """

    base_pos_w, base_quat_w, linear_velocity_w, angular_velocity_w = _flight_base_state_w(
        env, asset_cfg
    )
    reference_pos_w, reference_quat_w = _reference_pose_w(
        env, reference_pos, reference_quat, reference_is_env_local
    )
    position_error = quat_apply_inverse(reference_quat_w, reference_pos_w - base_pos_w)
    attitude_error = flight_base_attitude_error(env, asset_cfg, reference_quat)
    linear_velocity_body = quat_apply_inverse(base_quat_w, linear_velocity_w)
    angular_velocity_body = quat_apply_inverse(base_quat_w, angular_velocity_w)
    return torch.cat(
        (position_error, attitude_error, linear_velocity_body, angular_velocity_body), dim=-1
    )


# Compatibility alias for older probes and exported metadata.
flight_base_state_direct_rotor = flight_base_state_body


# Concise aliases for environment configurations.
base_position_error = flight_base_position_error
base_attitude_error = flight_base_attitude_error
base_linear_velocity = flight_base_linear_velocity_reference
base_angular_velocity = flight_base_angular_velocity_body


def _wrench_action_term(env: ManagerBasedEnv, action_name: str | None):
    if action_name is not None:
        term = env.action_manager.get_term(action_name)
        if not hasattr(term, "actual_rotor_thrusts"):
            raise TypeError(f"Action term {action_name!r} does not expose rotor thrusts")
        return term

    candidates = []
    for name in env.action_manager.active_terms:
        term = env.action_manager.get_term(name)
        if hasattr(term, "actual_rotor_thrusts"):
            candidates.append((name, term))
    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one action term exposing actual_rotor_thrusts; "
            f"found {[name for name, _ in candidates]}"
        )
    return candidates[0][1]


def rotor_thrusts(
    env: ManagerBasedEnv,
    action_name: str | None = None,
    normalize: bool = True,
) -> torch.Tensor:
    r"""Actual six-rotor thrust after motor dynamics.

    With normalization enabled, a hover action term may provide a task-level
    per-rotor scale matching its bounded collective range.  Other action terms
    fall back to the configured physical rotor maximum.
    """

    term = _wrench_action_term(env, action_name)
    thrust = term.actual_rotor_thrusts
    if not normalize:
        return thrust
    scale = getattr(term, "rotor_thrust_observation_scale_n", None)
    if scale is None:
        return thrust / float(term.multirotor_dynamics.max_rotor_thrust_n)
    scale = torch.as_tensor(scale, device=thrust.device, dtype=thrust.dtype).reshape(-1, 1)
    return thrust / scale.clamp_min(1.0e-6)


actual_rotor_thrusts = rotor_thrusts


def last_executed_action(env: ManagerBasedEnv) -> torch.Tensor:
    """Concatenate the unmodified raw action of every active action term."""

    actions = []
    for name in env.action_manager.active_terms:
        term = env.action_manager.get_term(name)
        actions.append(term.raw_actions)
    return torch.cat(actions, dim=-1)


def joint_pos(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    relative_to_default: bool = False,
) -> torch.Tensor:
    """Selected joint positions, optionally relative to articulation defaults."""

    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolved_joint_ids(asset, asset_cfg)
    position = _as_torch(asset.data.joint_pos)[:, ids]
    if relative_to_default:
        position = position - _as_torch(asset.data.default_joint_pos)[:, ids]
    return position


def joint_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Selected joint velocities in configured order."""

    asset: Articulation = env.scene[asset_cfg.name]
    return _as_torch(asset.data.joint_vel)[:, _resolved_joint_ids(asset, asset_cfg)]


def joint_pos_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolved_joint_ids(asset, asset_cfg)
    return _as_torch(asset.data.joint_pos)[:, ids] - _as_torch(asset.data.default_joint_pos)[:, ids]


def joint_vel_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolved_joint_ids(asset, asset_cfg)
    return _as_torch(asset.data.joint_vel)[:, ids] - _as_torch(asset.data.default_joint_vel)[:, ids]


def gripper_opening(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    closed_joint_pos: float = -0.5,
    open_joint_pos: float = 0.5,
) -> torch.Tensor:
    """Logical gripper opening in ``[0, 1]``."""

    asset: Articulation = env.scene[asset_cfg.name]
    position = _as_torch(asset.data.joint_pos)[:, _resolved_joint_ids(asset, asset_cfg)]
    span = max(float(open_joint_pos - closed_joint_pos), 1.0e-6)
    return torch.clamp((position - closed_joint_pos) / span, 0.0, 1.0)


def binary_gripper_command(env: ManagerBasedEnv, action_name: str = "gripper") -> torch.Tensor:
    """Return the executed binary gripper command (0 close, 1 open)."""

    try:
        term = env.action_manager.get_term(action_name)
        commanded_open = getattr(term, "commanded_open", None)
        if commanded_open is not None:
            return commanded_open.to(dtype=term.raw_actions.dtype).unsqueeze(-1)
        raw_action = term.raw_actions[:, 0]
    except (AttributeError, KeyError, IndexError):
        raw_action = torch.zeros(
            int(getattr(env, "num_envs", 1)),
            device=getattr(env, "device", "cpu"),
        )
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
    del robot_cfg, tcp_offset
    return frame_pose_w(env, EE_SENSOR_NAME, EE_TCP_FRAME)[0]


def left_fingertip_position_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return frame_pose_w(env, EE_SENSOR_NAME, LEFT_FINGERTIP_FRAME)[0]


def right_fingertip_position_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return frame_pose_w(env, EE_SENSOR_NAME, RIGHT_FINGERTIP_FRAME)[0]


def fingertip_positions_w(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    return left_fingertip_position_w(env), right_fingertip_position_w(env)


def bulb_position_w(
    env: ManagerBasedRLEnv,
    bulb_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    del bulb_cfg
    return frame_pose_w(env, BULB_SENSOR_NAME, BULB_FRAME)[0]


def bulb_grasp_position_w(
    env: ManagerBasedRLEnv,
    bulb_cfg: SceneEntityCfg | None = None,
    grasp_offset: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    del bulb_cfg, grasp_offset
    return frame_pose_w(env, BULB_SENSOR_NAME, GRASP_RING_FRAME)[0]


def tcp_to_bulb_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """World-frame vector from the TCP to the bulb grasp ring."""

    return bulb_grasp_position_w(env) - tcp_position_w(env)


def tcp_to_bulb_local(env: ManagerBasedRLEnv) -> torch.Tensor:
    """TCP-to-grasp vector expressed in the bulb grasp-ring frame."""

    bulb_pos_w, bulb_quat_w = frame_pose_w(env, BULB_SENSOR_NAME, GRASP_RING_FRAME)
    return quat_apply_inverse(bulb_quat_w, bulb_pos_w - tcp_position_w(env))


def tcp_grasp_attitude_error(
    env: ManagerBasedRLEnv,
    desired_tcp_quat_in_grasp: tuple[float, float, float, float],
) -> torch.Tensor:
    r"""TCP orientation error relative to the desired grasp-ring-relative pose.

    Let :math:`R_{WG}` be the world orientation of the grasp ring and
    :math:`R_{WT}` the world orientation of the TCP.  The measured relative
    orientation is

    .. math:: R_{GT}=R_{WG}^{T}R_{WT}.

    For the configured desired relative orientation :math:`R_{GT}^{*}`, this
    returns the three-dimensional geometric error

    .. math::

       e_{R,T}=\frac{1}{2}\left((R_{GT}^{*})^{T}R_{GT}
       -R_{GT}^{T}R_{GT}^{*}\right)^{\vee}.

    The desired quaternion is deliberately explicit: the grasp ring's USD
    axes need not equal the validated TCP grasp axes.  Expressing both sides
    in the moving grasp frame makes this observation invariant to a common
    rigid motion of the flying platform and target assembly.
    """

    _, tcp_quat_w = frame_pose_w(env, EE_SENSOR_NAME, EE_TCP_FRAME)
    _, grasp_quat_w = frame_pose_w(env, BULB_SENSOR_NAME, GRASP_RING_FRAME)
    measured_relative = matrix_from_quat(grasp_quat_w).transpose(-1, -2) @ matrix_from_quat(
        tcp_quat_w
    )
    desired_quat = torch.as_tensor(
        desired_tcp_quat_in_grasp,
        device=measured_relative.device,
        dtype=measured_relative.dtype,
    ).reshape(1, 4)
    desired_norm = torch.linalg.vector_norm(desired_quat, dim=-1, keepdim=True)
    if not bool(torch.isfinite(desired_norm).all()) or bool((desired_norm <= 1.0e-8).any()):
        raise ValueError("desired_tcp_quat_in_grasp must be a finite non-zero quaternion")
    desired_quat = desired_quat / desired_norm
    desired_rotation = matrix_from_quat(desired_quat).expand(measured_relative.shape[0], -1, -1)
    relative_error = desired_rotation.transpose(-1, -2) @ measured_relative
    skew = 0.5 * (relative_error - relative_error.transpose(-1, -2))
    return torch.stack((skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]), dim=-1)


def tcp_to_bulb_in_tcp_frame(env: ManagerBasedRLEnv) -> torch.Tensor:
    """TCP-to-grasp vector expressed in the current TCP frame."""

    tcp_pos_w, tcp_quat_w = frame_pose_w(env, EE_SENSOR_NAME, EE_TCP_FRAME)
    return quat_apply_inverse(tcp_quat_w, bulb_grasp_position_w(env) - tcp_pos_w)


# The policy-facing default is deliberately local, unlike the fixed-platform
# task's historical world-coordinate observation.
tcp_to_bulb = tcp_to_bulb_local


def bulb_rotation_progress(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
) -> torch.Tensor:
    """Normalized positive unscrewing progress from the bulb screw joint."""

    if target_angle_rad <= 0.0:
        raise ValueError("target_angle_rad must be positive")
    bulb: Articulation = env.scene[asset_cfg.name]
    angle = _as_torch(bulb.data.joint_pos)[:, _resolved_joint_ids(bulb, asset_cfg)[0]]
    return torch.clamp(-angle / float(target_angle_rad), 0.0, 1.0).unsqueeze(-1)


def bulb_rotation_velocity(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Signed unscrewing angular velocity in rad/s."""

    bulb: Articulation = env.scene[asset_cfg.name]
    velocity = _as_torch(bulb.data.joint_vel)[:, _resolved_joint_ids(bulb, asset_cfg)[0]]
    return (-velocity).unsqueeze(-1)


def bulb_task_state(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
) -> dict[str, torch.Tensor]:
    bulb: Articulation = env.scene[asset_cfg.name]
    ids = _resolved_joint_ids(bulb, asset_cfg)
    angle = _as_torch(bulb.data.joint_pos)[:, ids[0]]
    velocity = _as_torch(bulb.data.joint_vel)[:, ids[0]]
    progress = torch.clamp(-angle / float(target_angle_rad), 0.0, 1.0)
    return {
        "bulb_angle": angle,
        "bulb_velocity": velocity,
        "bulb_progress": progress,
        "success": -angle > float(target_angle_rad),
        "tcp_distance": torch.linalg.vector_norm(tcp_to_bulb_local(env), dim=-1),
    }


def bulb_task_features(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
) -> torch.Tensor:
    """Fixed-task-compatible compact bulb/gripper features."""

    robot = env.scene["robot"]
    ids, _ = robot.find_joints("gripper_joint_r1", preserve_order=True)
    opening = torch.clamp(_as_torch(robot.data.joint_pos)[:, ids[0]] + 0.5, 0.0, 1.0)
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


def grasp_features(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
) -> torch.Tensor:
    return bulb_task_features(env, asset_cfg, target_angle_rad)


def grasp_hold_features(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_angle_rad: float,
) -> torch.Tensor:
    return bulb_task_features(env, asset_cfg, target_angle_rad)


def reset_bulb_task_state(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None = None,
) -> None:
    del env, env_ids


reset_grasp_task_state = reset_bulb_task_state


__all__ = [
    "actual_rotor_thrusts",
    "base_angular_velocity",
    "base_attitude_error",
    "base_linear_velocity",
    "base_position_error",
    "binary_gripper_command",
    "bulb_grasp_position_w",
    "bulb_position_w",
    "bulb_rotation_progress",
    "bulb_rotation_velocity",
    "bulb_task_features",
    "bulb_task_state",
    "fingertip_positions_w",
    "flight_base_angular_velocity_body",
    "flight_base_attitude_error",
    "flight_base_state_body",
    "flight_base_state_direct_rotor",
    "flight_base_linear_velocity_reference",
    "flight_base_position_error",
    "flight_base_state",
    "frame_pose_w",
    "frame_source_pose_w",
    "geometric_attitude_error",
    "grasp_features",
    "grasp_hold_features",
    "gripper_opening",
    "joint_pos",
    "joint_pos_rel",
    "joint_vel",
    "joint_vel_rel",
    "last_executed_action",
    "left_fingertip_position_w",
    "reset_bulb_task_state",
    "reset_grasp_task_state",
    "right_fingertip_position_w",
    "rotor_thrusts",
    "tcp_position_w",
    "tcp_grasp_attitude_error",
    "tcp_to_bulb",
    "tcp_to_bulb_in_tcp_frame",
    "tcp_to_bulb_local",
    "tcp_to_bulb_w",
]
