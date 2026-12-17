# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint of an RL agent from RSL-RL."""

import argparse
import contextlib
import math
import os
import time

import gymnasium as gym
import torch

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.math import matrix_from_quat
from isaaclab.utils.string import list_intersection, string_to_callable

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.seed import configure_seed
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg, create_rsl_rl_runner, wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import (
    apply_env_overrides, apply_video_recording, close_env, pre_launch_video_config, resolve_published_checkpoint,
)
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg
from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config, setup_preset_cli

# The local CLI shim adds the checkout root, as in the training launcher.
import cli_args  # isort: skip
from learning.rl_common.profiles import FIXED

FIXED.register()
from bulb_removal_rl.tasks.manager_based.bulb_removal_rl import mdp as bulb_mdp
from bulb_removal_rl.tasks.manager_based.bulb_removal_rl.bulb_removal_rl_env_cfg import (
    GRASP_DISTANCE_THRESHOLD,
    ALIGN_EE_BULB_THRESHOLD,
    FINGERTIP_WORLD_X_DISTANCE_THRESHOLD,
    GRIPPER_EFFECTIVE_CLOSED_THRESHOLD,
    GRIPPER_JOINT_NAME,
    GRIPPER_OPEN_POS,
    SCREW_JOINT_NAME,
)
from bulb_removal_rl.tasks.manager_based.bulb_removal_rl.mdp import rewards as bulb_rewards

GRIPPER_ASSET_CFG = SceneEntityCfg(
    "robot",
    joint_names=[GRIPPER_JOINT_NAME],
    preserve_order=True,
)

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from RSL-RL.")
parser.add_argument("--video", nargs="?", const="viz:kit", default=None, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--diagnose_grasp",
    action="store_true",
    default=False,
    help="Print single-environment grasp gates and current-episode pass fractions.",
)
parser.add_argument(
    "--grasp_metrics_interval",
    type=float,
    default=0.1,
    help="Simulated seconds between --diagnose_grasp reports (default: 0.1).",
)
parser.add_argument("--external_callback", default=None, help="Fully qualified path to an externally defined callback.")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining_args = setup_preset_cli(parser)

if not math.isfinite(args_cli.grasp_metrics_interval) or args_cli.grasp_metrics_interval <= 0.0:
    parser.error("--grasp_metrics_interval must be finite and positive")


# Call an external callback if requested. This gives opportunity to external code to register the environments
# The function is expected to return a list of arguments that were not consumed by the callback.
remaining_args_env_registration = None
if args_cli.external_callback:
    external_callback_function = string_to_callable(args_cli.external_callback, separator=".")
    remaining_args_env_registration = external_callback_function()

remaining_args = list_intersection(remaining_args, remaining_args_env_registration)


def print_reward_diagnostics(env, timestep: int) -> None:
    """Print exact grasp gates and current-episode pass fractions for environment zero."""

    base_env = env.unwrapped
    left_pos, right_pos = bulb_mdp.fingertip_positions_w(base_env)
    grasp_pos = bulb_mdp.bulb_grasp_position_w(base_env)
    tcp_delta = bulb_mdp.tcp_to_bulb(base_env)
    tcp_distance = torch.linalg.norm(tcp_delta, dim=-1)
    left_x_distance = torch.abs(left_pos[:, 0] - grasp_pos[:, 0])
    right_x_distance = torch.abs(right_pos[:, 0] - grasp_pos[:, 0])
    tcp_quat = bulb_mdp.frame_pose_w(base_env, "ee_frame", "ee_tcp")[1]
    tcp_x_w = matrix_from_quat(tcp_quat)[..., :, 0]
    left_tcp_x = torch.sum((left_pos - grasp_pos) * tcp_x_w, dim=-1)
    right_tcp_x = torch.sum((right_pos - grasp_pos) * tcp_x_w, dim=-1)
    robot = base_env.scene["robot"]
    gripper_ids, _ = robot.find_joints(GRIPPER_JOINT_NAME, preserve_order=True)
    gripper_pos = robot.data.joint_pos.torch[:, gripper_ids[0]]
    bulb = base_env.scene["bulb"]
    screw_ids, _ = bulb.find_joints(SCREW_JOINT_NAME, preserve_order=True)
    bulb_angle = -bulb.data.joint_pos.torch[:, screw_ids[0]]
    rotate_term = base_env.reward_manager.get_term_cfg("rotate_progress").func
    pose_dot = bulb_rewards._align_ee_bulb_dot(base_env)
    (
        tcp_close,
        pose_aligned,
        fingertips_enclosed,
        fingertips_world_x_close,
        gripper_closed,
        effective_grasp,
    ) = bulb_rewards._effective_grasp_masks(
        base_env,
        GRASP_DISTANCE_THRESHOLD,
        ALIGN_EE_BULB_THRESHOLD,
        FINGERTIP_WORLD_X_DISTANCE_THRESHOLD,
        GRIPPER_EFFECTIVE_CLOSED_THRESHOLD,
        GRIPPER_ASSET_CFG,
    )
    envelope = tcp_close & pose_aligned & fingertips_enclosed & fingertips_world_x_close
    close_reward = envelope.to(gripper_pos.dtype) * (GRIPPER_OPEN_POS - gripper_pos)
    rotate_reward = effective_grasp.to(bulb_angle.dtype) * bulb_angle

    metric_steps = int(rotate_term.metric_steps[0].item())
    denominator = max(metric_steps, 1)
    tcp_close_fraction = rotate_term.tcp_close_steps[0].item() / denominator
    pose_aligned_fraction = rotate_term.pose_aligned_steps[0].item() / denominator
    fingertips_enclosed_fraction = rotate_term.fingertips_enclosed_steps[0].item() / denominator
    fingertips_world_x_close_fraction = (
        rotate_term.fingertips_world_x_close_steps[0].item() / denominator
    )
    envelope_fraction = rotate_term.envelope_steps[0].item() / denominator
    effective_grasp_fraction = rotate_term.effective_grasp_steps[0].item() / denominator

    print(
        "[GRASP_LIVE] "
        f"global_step={timestep} episode_steps={metric_steps} "
        f"t={metric_steps * base_env.step_dt:.3f}s "
        f"grasp_minus_tcp_world_mm=({1000.0 * tcp_delta[0, 0].item():.1f},"
        f"{1000.0 * tcp_delta[0, 1].item():.1f},"
        f"{1000.0 * tcp_delta[0, 2].item():.1f}) "
        f"tcp_mm={1000.0 * tcp_distance[0].item():.1f} tcp_ok={int(tcp_close[0].item())} "
        f"pose_dot={pose_dot[0].item():.4f} pose_ok={int(pose_aligned[0].item())} "
        f"left_tcp_x={1000.0 * left_tcp_x[0].item():.1f}mm "
        f"right_tcp_x={1000.0 * right_tcp_x[0].item():.1f}mm "
        f"enclosed={int(fingertips_enclosed[0].item())} "
        f"left_world_x={1000.0 * left_x_distance[0].item():.1f}mm "
        f"right_world_x={1000.0 * right_x_distance[0].item():.1f}mm "
        f"world_x_ok={int(fingertips_world_x_close[0].item())} "
        f"q_r1={gripper_pos[0].item():.3f}rad closed={int(gripper_closed[0].item())} "
        f"envelope={int(envelope[0].item())} "
        f"effective_grasp={int(effective_grasp[0].item())} "
        f"close_reward={close_reward[0].item():.3f} "
        f"rotate_reward={rotate_reward[0].item():.3f} "
        f"frac_tcp={tcp_close_fraction:.4f} "
        f"frac_pose={pose_aligned_fraction:.4f} "
        f"frac_enclosed={fingertips_enclosed_fraction:.4f} "
        f"frac_world_x={fingertips_world_x_close_fraction:.4f} "
        f"frac_envelope={envelope_fraction:.4f} "
        f"frac_effective={effective_grasp_fraction:.4f} "
        f"max_progress={rotate_term.max_rotation_progress[0].item():.3f} "
        f"bulb={torch.rad2deg(bulb_angle[0]).item():.3f}deg"
    )


def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        apply_env_overrides(args_cli, env_cfg)
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        agent_cfg.device = env_cfg.sim.device
        env_cfg.seed = agent_cfg.seed

        # specify directory for logging experiments
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        if args_cli.use_pretrained_checkpoint:
            resume_path = resolve_published_checkpoint("rsl_rl", args_cli.task, env_cfg, args_cli.agent)
            if not resume_path:
                print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
                return
        elif args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

        log_dir = os.path.dirname(resume_path)

        # set the log directory for the environment
        env_cfg.log_dir = log_dir

        apply_video_recording(env_cfg, log_dir, args_cli, subdir="play", checkpoint_path=resume_path)
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
        env = gym.make(args_cli.task, cfg=env_cfg)
        # Late binding closes the outer wrapper, or the raw env if wrapping fails.
        cleanup.callback(lambda: close_env(env))
        env = wrap_rsl_rl_env(env, agent_cfg)
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        if args_cli.deterministic:
            configure_seed(env_cfg.seed, torch_deterministic=True)
        runner.load(resume_path, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        export_model_dir = os.path.join(log_dir, "exported")
        runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
        runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")

        dt = env.unwrapped.step_dt
        grasp_metrics_interval_steps = max(1, round(args_cli.grasp_metrics_interval / dt))
        if args_cli.diagnose_grasp:
            print(
                "[GRASP_DIAG_CONFIG] "
                f"requested_interval={args_cli.grasp_metrics_interval:.4f}s "
                f"actual_interval={grasp_metrics_interval_steps * dt:.4f}s "
                f"tcp_threshold={1000.0 * GRASP_DISTANCE_THRESHOLD:.1f}mm "
                f"pose_dot_threshold={ALIGN_EE_BULB_THRESHOLD:.3f} "
                f"fingertip_world_x_threshold="
                f"{1000.0 * FINGERTIP_WORLD_X_DISTANCE_THRESHOLD:.1f}mm "
                f"gripper_closed_threshold={GRIPPER_EFFECTIVE_CLOSED_THRESHOLD:.3f}rad"
            )

        # reset environment
        obs = env.get_observations()
        timestep = 0
        # simulate environment
        try:
            while True:
                start_time = time.time()
                # run everything in inference mode
                with torch.inference_mode():
                    # agent stepping
                    actions = policy(obs)
                    # env stepping
                    obs, _, dones, _ = env.step(actions)
                    # reset recurrent states for episodes that have terminated
                    policy.reset(dones)
                timestep += 1
                done_now = bool(torch.as_tensor(dones).any().item())
                if (
                    args_cli.diagnose_grasp
                    and timestep % grasp_metrics_interval_steps == 0
                    and not done_now
                ):
                    print_reward_diagnostics(env, timestep)
                if args_cli.diagnose_grasp and not args_cli.video and timestep >= env.unwrapped.max_episode_length:
                    log = env.unwrapped.extras.setdefault("log", {})
                    num_envs = int(env.unwrapped.num_envs)
                    tcp_close_fraction = float(
                        log.get("Metrics/Grasp/tcp_close_time_fraction", 0.0)
                    )
                    pose_aligned_fraction = float(
                        log.get("Metrics/Grasp/pose_aligned_time_fraction", 0.0)
                    )
                    fingertips_enclosed_fraction = float(
                        log.get("Metrics/Grasp/fingertips_enclosed_time_fraction", 0.0)
                    )
                    fingertips_world_x_close_fraction = float(
                        log.get("Metrics/Grasp/fingertips_world_x_close_time_fraction", 0.0)
                    )
                    envelope_fraction = float(
                        log.get("Metrics/Grasp/envelope_time_fraction", 0.0)
                    )
                    effective_grasp_fraction = float(
                        log.get("Metrics/Grasp/effective_grasp_time_fraction", 0.0)
                    )
                    max_rotation_progress = float(
                        log.get("Metrics/Progress/max_rotation_progress", 0.0)
                    )
                    print(
                        f"[REWARD_SUMMARY] num_envs={num_envs} "
                        f"tcp_close_time_fraction={tcp_close_fraction:.4f} "
                        f"pose_aligned_time_fraction={pose_aligned_fraction:.4f} "
                        f"fingertips_enclosed_time_fraction={fingertips_enclosed_fraction:.4f} "
                        f"fingertips_world_x_close_time_fraction="
                        f"{fingertips_world_x_close_fraction:.4f} "
                        f"envelope_time_fraction={envelope_fraction:.4f} "
                        f"effective_grasp_time_fraction={effective_grasp_fraction:.4f} "
                        f"max_rotation_progress={max_rotation_progress:.4f}"
                    )
                    break
                if args_cli.video:
                    if timestep == args_cli.video_length:
                        break

                sleep_time = dt - (time.time() - start_time)
                if args_cli.real_time and sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main(*resolve_task_config(args_cli.task, args_cli.agent, overrides=remaining_args))
