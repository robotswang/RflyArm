# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

import argparse
import contextlib
import os
import time

import gymnasium as gym
import torch

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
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

# The rotor visualizer imports the extension's task-specific rotor definitions.
import cli_args  # isort: skip
from learning.rl_common.profiles import HOVER

HOVER.register()
from _rotor_visualizer import install_rotor_visualization  # isort: skip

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
parser.add_argument("--external_callback", default=None, help="Fully qualified path to an externally defined callback.")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining_args = setup_preset_cli(parser)


# Call an external callback if requested. This gives opportunity to external code to register the environments
# The function is expected to return a list of arguments that were not consumed by the callback.
remaining_args_env_registration = None
if args_cli.external_callback:
    external_callback_function = string_to_callable(args_cli.external_callback, separator=".")
    remaining_args_env_registration = external_callback_function()

remaining_args = list_intersection(remaining_args, remaining_args_env_registration)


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
        # Restore the rotor transforms while the stage is still alive.
        cleanup.callback(lambda: close_env(env))
        rotor_render_hook = install_rotor_visualization(env.unwrapped)
        if rotor_render_hook is not None:
            cleanup.callback(rotor_render_hook.close)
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
                if args_cli.video:
                    timestep += 1
                    if timestep == args_cli.video_length:
                        break

                sleep_time = dt - (time.time() - start_time)
                if args_cli.real_time and sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main(*resolve_task_config(args_cli.task, args_cli.agent, overrides=remaining_args))
