# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to run an environment with zero action agent."""

import argparse
import contextlib
import sys

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401
from isaaclab_tasks.utils import (
    add_launcher_args,
    launch_simulation,
    resolve_task_config,
    setup_preset_cli,
)

# add argparse arguments
parser = argparse.ArgumentParser(description="Zero agent for Isaac Lab environments.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-RFlyArm-BulbRemoval-Hover-v0",
    help="Name of the task.",
)
parser.add_argument("--max_steps", type=int, default=1000, help="Maximum environment steps; <=0 runs forever.")
# append AppLauncher cli args
add_launcher_args(parser)
# simple agents should open Kit visualizer by default
parser.set_defaults(visualizer=["kit"])
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

import bulb_removal_hover_rl.tasks  # noqa: F401


def main():
    """Zero actions agent with Isaac Lab environment."""

    torch.manual_seed(42)

    # parse configuration via Hydra (supports preset selection, e.g. env.sim.physics=newton_mjwarp)
    env_cfg, _ = resolve_task_config(args_cli.task, "")

    with launch_simulation(env_cfg, args_cli):
        # override with CLI arguments
        env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
        if args_cli.disable_fabric:
            env_cfg.sim.use_fabric = False

        # create environment
        env = gym.make(args_cli.task, cfg=env_cfg)

        # print info (this is vectorized environment)
        print(f"[INFO]: Gym observation space: {env.observation_space}")
        print(f"[INFO]: Gym action space: {env.action_space}")
        # reset environment
        env.reset()
        # simulate environment
        # Keep running while a visualizer is open, with max_steps as a safety bound.
        sim = env.unwrapped.sim
        # The six policy actions command only the arm and gripper.  The
        # zero-dimensional flight-controller term maintains hover internally;
        # zero policy action keeps the arm at its default pose and opens the gripper.
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        step_count = 0
        terminated_count = 0
        truncated_count = 0
        while True:
            if sim.visualizers:
                # visualizer mode: run until the visualizer window is closed
                if not any(v.is_running() and not v.is_closed for v in sim.visualizers):
                    break
            # run everything in inference mode
            with torch.inference_mode():
                # apply actions
                observations, rewards, terminated, truncated, _ = env.step(actions)
                observation_values = observations.values() if isinstance(observations, dict) else (observations,)
                if not all(bool(torch.isfinite(value).all().item()) for value in observation_values):
                    raise RuntimeError("Non-finite observation detected")
                if not bool(torch.isfinite(rewards).all().item()):
                    raise RuntimeError("Non-finite reward detected")
                terminated_count += int(terminated.sum().item())
                truncated_count += int(truncated.sum().item())
            step_count += 1
            if args_cli.max_steps > 0 and step_count >= args_cli.max_steps:
                break
        print(
            f"[INFO]: Completed {step_count} steps; "
            f"terminations={terminated_count}, truncations={truncated_count}"
        )
        # close the simulator
        env.close()


if __name__ == "__main__":
    # run the main function
    main()
