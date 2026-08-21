# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Measure closed-loop hover stability with zero manipulation action.

The filename is retained for compatibility with existing commands.  Flight is
now controlled by the task-local, policy-independent controller; PPO exposes
only five arm commands and one gripper command.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys

import gymnasium as gym
import torch
import warp as wp

import isaaclab_tasks  # noqa: F401

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401
from isaaclab.utils.math import matrix_from_quat
from isaaclab_tasks.utils import (
    add_launcher_args,
    launch_simulation,
    resolve_task_config,
    setup_preset_cli,
)

import bulb_removal_hover_rl.tasks  # noqa: F401, E402


parser = argparse.ArgumentParser(
    description="Measure RFlyArm independent-controller hover stability."
)
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-RFlyArm-BulbRemoval-Hover-v0",
    help="Registered RFlyArm task.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of probe environments.")
parser.add_argument(
    "--duration_s",
    type=float,
    default=8.0,
    help="Maximum first-episode duration to measure in seconds.",
)
parser.add_argument(
    "--arm_action_amplitude",
    type=float,
    default=0.0,
    help="Common position-offset action for the five arm joints in radians.",
)
parser.add_argument(
    "--arm_step_time_s",
    type=float,
    default=0.0,
    help="Apply the arm action at this time; zero gives a fixed action from the start.",
)
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable Fabric and use USD I/O operations.",
)
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


EXPECTED_ACTION_TERMS = ("flight_controller", "arm", "gripper")
EXPECTED_ACTION_TERM_DIMS = (0, 5, 1)
EXPECTED_ACTION_DIM = 6
EXPECTED_POLICY_OBS_DIM = 38
EXPECTED_PHYSICS_DT_S = 1.0 / 100.0
EXPECTED_CONTROL_DT_S = 1.0 / 50.0


def _as_torch(array) -> torch.Tensor:
    return getattr(array, "torch", array)


def _observation_values(observations) -> tuple[torch.Tensor, ...]:
    """Return observation tensors regardless of Gym dictionary wrapping."""

    return tuple(observations.values()) if isinstance(observations, dict) else (observations,)


def _assert_finite_step(observations, rewards: torch.Tensor) -> None:
    finite_observations = all(
        bool(torch.isfinite(value).all().item())
        for value in _observation_values(observations)
    )
    if not finite_observations:
        raise RuntimeError("The environment returned a NaN or Inf observation")
    if not bool(torch.isfinite(rewards).all().item()):
        raise RuntimeError("The environment returned a NaN or Inf reward")


def _validate_interface(env) -> None:
    unwrapped = env.unwrapped
    action_terms = tuple(unwrapped.action_manager.active_terms)
    action_dims = tuple(int(value) for value in unwrapped.action_manager.action_term_dim)
    if action_terms != EXPECTED_ACTION_TERMS:
        raise AssertionError(
            f"Expected action terms {EXPECTED_ACTION_TERMS}, got {action_terms}"
        )
    if action_dims != EXPECTED_ACTION_TERM_DIMS:
        raise AssertionError(
            f"Expected action term dimensions {EXPECTED_ACTION_TERM_DIMS}, got {action_dims}"
        )
    if int(unwrapped.action_manager.total_action_dim) != EXPECTED_ACTION_DIM:
        raise AssertionError(
            f"Expected {EXPECTED_ACTION_DIM} policy actions, "
            f"got {unwrapped.action_manager.total_action_dim}"
        )

    policy_shape = tuple(unwrapped.observation_manager.group_obs_dim["policy"])
    if policy_shape != (EXPECTED_POLICY_OBS_DIM,):
        raise AssertionError(
            f"Expected policy observation shape ({EXPECTED_POLICY_OBS_DIM},), got {policy_shape}"
        )

    physics_dt = float(unwrapped.physics_dt)
    control_dt = float(unwrapped.step_dt)
    if not math.isclose(physics_dt, EXPECTED_PHYSICS_DT_S, abs_tol=1.0e-9):
        raise AssertionError(
            f"Expected 100 Hz physics ({EXPECTED_PHYSICS_DT_S:.6f} s), got {physics_dt:.6f} s"
        )
    if not math.isclose(control_dt, EXPECTED_CONTROL_DT_S, abs_tol=1.0e-9):
        raise AssertionError(
            f"Expected 50 Hz control ({EXPECTED_CONTROL_DT_S:.6f} s), got {control_dt:.6f} s"
        )

    flight_term = unwrapped.action_manager.get_term("flight_controller")
    required = (
        "controller",
        "multirotor_dynamics",
        "target_rotor_thrusts",
        "actual_rotor_thrusts",
        "actual_wrench",
        "allocation_error",
    )
    missing = [name for name in required if not hasattr(flight_term, name)]
    if missing:
        raise TypeError(f"flight_controller is missing diagnostic attributes: {missing}")

    print(
        "[PASS] interface: flight_controller(0) + arm(5) + gripper(1), "
        "policy_action=6, policy_observation=38"
    )
    print("[PASS] timing: physics=100 Hz, policy/control/observation=50 Hz")


def _flight_state(env, body_id: int) -> tuple[torch.Tensor, ...]:
    """Read flight-base world pose and velocity from the articulation buffers."""

    data = env.unwrapped.scene["robot"].data
    position = getattr(data, "body_pos_w", None)
    quaternion = getattr(data, "body_quat_w", None)
    linear_velocity = getattr(data, "body_lin_vel_w", None)
    angular_velocity = getattr(data, "body_ang_vel_w", None)
    if (
        position is None
        or quaternion is None
        or linear_velocity is None
        or angular_velocity is None
    ):
        pose = _as_torch(data.body_link_pose_w)
        velocity = _as_torch(data.body_com_vel_w)
        position = pose[..., :3]
        quaternion = pose[..., 3:]
        linear_velocity = velocity[..., :3]
        angular_velocity = velocity[..., 3:]
    else:
        position = _as_torch(position)
        quaternion = _as_torch(quaternion)
        linear_velocity = _as_torch(linear_velocity)
        angular_velocity = _as_torch(angular_velocity)

    quaternion = quaternion[:, body_id]
    quaternion = quaternion / torch.linalg.vector_norm(
        quaternion, dim=-1, keepdim=True
    ).clamp_min(1.0e-8)
    return (
        position[:, body_id],
        quaternion,
        linear_velocity[:, body_id],
        angular_velocity[:, body_id],
    )


def _hover_metrics(
    env, body_id: int, target_position_w: torch.Tensor
) -> dict[str, torch.Tensor]:
    position, quaternion, linear_velocity, angular_velocity = _flight_state(env, body_id)
    body_z_w = matrix_from_quat(quaternion)[:, :, 2]
    tilt_cosine = body_z_w[:, 2].clamp(-1.0, 1.0)
    return {
        "position_error_m": torch.linalg.vector_norm(position - target_position_w, dim=-1),
        "tilt_rad": torch.acos(tilt_cosine),
        "linear_speed_m_s": torch.linalg.vector_norm(linear_velocity, dim=-1),
        "angular_speed_rad_s": torch.linalg.vector_norm(angular_velocity, dim=-1),
    }


def _format_metric(name: str, rms: float, peak: float) -> str:
    if name == "tilt_rad":
        return (
            f"  tilt:               RMS={rms:.6f} rad ({math.degrees(rms):.3f} deg), "
            f"peak={peak:.6f} rad ({math.degrees(peak):.3f} deg)"
        )
    labels = {
        "position_error_m": ("position error", "m"),
        "linear_speed_m_s": ("linear speed", "m/s"),
        "angular_speed_rad_s": ("angular speed", "rad/s"),
    }
    label, unit = labels[name]
    return f"  {label + ':':20s} RMS={rms:.6f} {unit}, peak={peak:.6f} {unit}"


def _format_wrench(values: torch.Tensor) -> str:
    return "[" + ", ".join(f"{value:.6f}" for value in values.tolist()) + "]"


def run_hover_probe(
    env,
    duration_s: float,
    arm_action_amplitude: float,
    arm_step_time_s: float,
) -> None:
    """Measure each environment's first episode without counting auto-resets."""

    unwrapped = env.unwrapped
    observations, _ = env.reset()
    reset_rewards = torch.zeros(unwrapped.num_envs, device=unwrapped.device)
    _assert_finite_step(observations, reset_rewards)

    flight_term = unwrapped.action_manager.get_term("flight_controller")
    controller = flight_term.controller
    dynamics = flight_term.multirotor_dynamics
    body_id = int(controller.body_id)
    target_position_w = controller.target_position
    actions = torch.zeros(env.action_space.shape, device=unwrapped.device)
    control_dt = float(unwrapped.step_dt)
    maximum_steps = max(1, int(round(duration_s / control_dt)))
    measured_duration_s = maximum_steps * control_dt

    metric_names = (
        "position_error_m",
        "tilt_rad",
        "linear_speed_m_s",
        "angular_speed_rad_s",
    )
    sum_squared = {
        name: torch.zeros((), dtype=torch.float64, device=unwrapped.device)
        for name in metric_names
    }
    peak = {
        name: torch.zeros((), dtype=torch.float32, device=unwrapped.device)
        for name in metric_names
    }
    sample_count = 0
    active = torch.ones(unwrapped.num_envs, dtype=torch.bool, device=unwrapped.device)
    done_step: list[int | None] = [None] * unwrapped.num_envs
    done_kind: list[str | None] = [None] * unwrapped.num_envs
    done_terms: list[list[str]] = [[] for _ in range(unwrapped.num_envs)]
    termination_names = tuple(unwrapped.termination_manager.active_terms)
    term_hit_counts = {name: 0 for name in termination_names}
    requested_wrench_peak = torch.zeros(4, device=unwrapped.device)
    applied_wrench_peak = torch.zeros(4, device=unwrapped.device)
    allocation_error_peak = torch.zeros(4, device=unwrapped.device)
    allocation_error_norm_peak = torch.zeros((), device=unwrapped.device)
    target_rotor_peak = torch.zeros((), device=unwrapped.device)
    applied_rotor_peak = torch.zeros((), device=unwrapped.device)
    lower_saturation_count = torch.zeros((), dtype=torch.long, device=unwrapped.device)
    upper_saturation_count = torch.zeros((), dtype=torch.long, device=unwrapped.device)
    rotor_sample_count = 0
    max_rotor_thrust_n = float(dynamics.max_rotor_thrust_n)
    saturation_tolerance_n = max(1.0e-5 * max_rotor_thrust_n, 1.0e-6)
    steps_executed = 0

    print(
        f"[INFO] arm excitation: amplitude={arm_action_amplitude:+.6f} rad, "
        f"start={arm_step_time_s:.3f} s; gripper action=0 (open)"
    )

    for step_index in range(maximum_steps):
        metrics = _hover_metrics(env, body_id, target_position_w)
        for name, values in metrics.items():
            selected = values[active]
            if not bool(torch.isfinite(selected).all().item()):
                raise RuntimeError(f"Non-finite hover metric detected: {name}")
            sum_squared[name] += selected.to(torch.float64).square().sum()
            if selected.numel() > 0:
                peak[name] = torch.maximum(peak[name], selected.max())
        sample_count += int(active.sum().item())

        if step_index * control_dt >= arm_step_time_s:
            actions[:, :5] = arm_action_amplitude
        else:
            actions[:, :5] = 0.0
        with torch.inference_mode():
            observations, rewards, terminated, truncated, _ = env.step(actions)
        steps_executed = step_index + 1
        _assert_finite_step(observations, rewards)

        newly_done = active & (terminated | truncated)
        # Isaac Lab has already reset completed environments at this point;
        # exclude their reset diagnostics from the first-episode statistics.
        diagnostic_active = active & ~newly_done
        requested_wrench = dynamics.last_requested_wrench[diagnostic_active]
        applied_wrench = flight_term.actual_wrench[diagnostic_active]
        allocation_error = flight_term.allocation_error[diagnostic_active]
        target_rotors = flight_term.target_rotor_thrusts[diagnostic_active]
        applied_rotors = flight_term.actual_rotor_thrusts[diagnostic_active]
        if requested_wrench.numel() > 0:
            requested_wrench_peak = torch.maximum(
                requested_wrench_peak, requested_wrench.abs().amax(dim=0)
            )
            applied_wrench_peak = torch.maximum(
                applied_wrench_peak, applied_wrench.abs().amax(dim=0)
            )
            allocation_error_peak = torch.maximum(
                allocation_error_peak, allocation_error.abs().amax(dim=0)
            )
            allocation_error_norm_peak = torch.maximum(
                allocation_error_norm_peak,
                torch.linalg.vector_norm(allocation_error, dim=-1).amax(),
            )
            target_rotor_peak = torch.maximum(target_rotor_peak, target_rotors.amax())
            applied_rotor_peak = torch.maximum(applied_rotor_peak, applied_rotors.amax())
            lower_saturation_count += (
                target_rotors <= saturation_tolerance_n
            ).sum()
            upper_saturation_count += (
                target_rotors >= max_rotor_thrust_n - saturation_tolerance_n
            ).sum()
            rotor_sample_count += target_rotors.numel()

        if bool(newly_done.any().item()):
            term_matrix = torch.stack(
                [unwrapped.termination_manager.get_term(name) for name in termination_names],
                dim=1,
            )
            done_indices = newly_done.nonzero(as_tuple=False).squeeze(-1)
            done_rows = term_matrix[done_indices].detach().cpu()
            terminated_rows = terminated[done_indices].detach().cpu()
            truncated_rows = truncated[done_indices].detach().cpu()
            for row_index, env_index_tensor in enumerate(done_indices.detach().cpu()):
                env_index = int(env_index_tensor.item())
                fired = [
                    name
                    for term_index, name in enumerate(termination_names)
                    if bool(done_rows[row_index, term_index].item())
                ]
                for name in fired:
                    term_hit_counts[name] += 1
                done_step[env_index] = steps_executed
                was_terminated = bool(terminated_rows[row_index].item())
                was_truncated = bool(truncated_rows[row_index].item())
                if was_terminated and was_truncated:
                    done_kind[env_index] = "terminated+truncated"
                elif was_terminated:
                    done_kind[env_index] = "terminated"
                else:
                    done_kind[env_index] = "truncated"
                done_terms[env_index] = fired
            active &= ~newly_done
            if not bool(active.any().item()):
                break

    if sample_count == 0:
        raise RuntimeError("Hover probe collected no samples")

    print(
        f"[RESULT] requested={duration_s:.3f} s, measured_limit={measured_duration_s:.3f} s, "
        f"executed={steps_executed} control steps, env_samples={sample_count}"
    )
    for name in metric_names:
        rms = math.sqrt(float(sum_squared[name].item()) / sample_count)
        print(_format_metric(name, rms, float(peak[name].item())))

    target_peak_n = float(target_rotor_peak.item())
    print("[FLIGHT CONTROL] component order=[Fz, tau_x, tau_y, tau_z]")
    print(
        "  requested wrench absolute peak [N, N*m, N*m, N*m]: "
        f"{_format_wrench(requested_wrench_peak.detach().cpu())}"
    )
    print(
        "  applied wrench absolute peak   [N, N*m, N*m, N*m]: "
        f"{_format_wrench(applied_wrench_peak.detach().cpu())}"
    )
    print(
        "  allocation error absolute peak [N, N*m, N*m, N*m]: "
        f"{_format_wrench(allocation_error_peak.detach().cpu())}"
    )
    print(f"  allocation error L2 peak: {float(allocation_error_norm_peak.item()):.6f}")
    print(
        f"  rotor target peak: {target_peak_n:.6f}/{max_rotor_thrust_n:.6f} N "
        f"({100.0 * target_peak_n / max_rotor_thrust_n:.2f}%); "
        f"applied peak={float(applied_rotor_peak.item()):.6f} N"
    )
    print(
        f"  rotor target saturation hits: lower={int(lower_saturation_count.item())}, "
        f"upper={int(upper_saturation_count.item())}, samples={rotor_sample_count}"
    )

    completed = sum(step is not None for step in done_step)
    terminated_count = sum(kind in ("terminated", "terminated+truncated") for kind in done_kind)
    truncated_count = sum(kind in ("truncated", "terminated+truncated") for kind in done_kind)
    print(
        f"[TERMINATION] completed={completed}/{unwrapped.num_envs}, "
        f"terminated={terminated_count}, truncated={truncated_count}, "
        f"still_active={unwrapped.num_envs - completed}"
    )
    for name in termination_names:
        print(f"  {name}: {term_hit_counts[name]}")
    if unwrapped.num_envs <= 16:
        for env_index in range(unwrapped.num_envs):
            if done_step[env_index] is None:
                print(f"  env[{env_index}]: active at {steps_executed * control_dt:.3f} s")
            else:
                terms = ", ".join(done_terms[env_index]) or "unknown"
                print(
                    f"  env[{env_index}]: {done_kind[env_index]} at "
                    f"{done_step[env_index] * control_dt:.3f} s ({terms})"
                )


def main() -> None:
    if args_cli.num_envs <= 0:
        raise ValueError("num_envs must be positive")
    if not math.isfinite(args_cli.duration_s) or args_cli.duration_s <= 0.0:
        raise ValueError("duration_s must be finite and positive")
    if not math.isfinite(args_cli.arm_action_amplitude):
        raise ValueError("arm_action_amplitude must be finite")
    if not math.isfinite(args_cli.arm_step_time_s) or args_cli.arm_step_time_s < 0.0:
        raise ValueError("arm_step_time_s must be finite and non-negative")

    torch.manual_seed(42)
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device
        if args_cli.disable_fabric:
            env_cfg.sim.use_fabric = False

        env = gym.make(args_cli.task, cfg=env_cfg)
        try:
            _validate_interface(env)
            with torch.inference_mode():
                run_hover_probe(
                    env,
                    args_cli.duration_s,
                    args_cli.arm_action_amplitude,
                    args_cli.arm_step_time_s,
                )
        finally:
            env.close()


if __name__ == "__main__":
    # CPU-only diagnostic fallback for machines without a CUDA driver.
    wp.get_device("cpu").pinned_allocator = wp.get_device("cpu").default_allocator
    main()
