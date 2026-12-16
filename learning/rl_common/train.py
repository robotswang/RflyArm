# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RFlyArm PPO training with Isaac Lab 3.1 and the original resume selectors."""

import argparse
from contextlib import ExitStack
from datetime import datetime
import os
from pathlib import Path
import sys
import time

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.seed import configure_seed
from isaaclab.utils.string import list_intersection
from isaaclab_rl.entrypoints.backends.cli_args_rsl_rl import register_external_tasks
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import (
    add_common_train_args,
    apply_env_overrides,
    apply_video_recording,
    close_env,
    create_isaaclab_env,
    dump_train_configs,
    enable_cameras_for_video,
    pre_launch_video_config,
    scoped_torch_backend_flags,
    wrap_sensor_capture,
)
from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config, setup_preset_cli

from . import cli_args
from .profiles import TaskProfile


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Train an RFlyArm PPO policy with RSL-RL.")
    add_common_train_args(
        parser, agent_default="rsl_rl_cfg_entry_point", agent_help="RSL-RL agent configuration entry point."
    )
    parser.add_argument("--external_callback", help="Callback to register additional tasks.")
    cli_args.add_rsl_rl_args(parser)
    add_launcher_args(parser)
    parser.set_defaults(video_length=200, video_interval=2000)
    external = register_external_tasks(argv)
    args, remaining = setup_preset_cli(parser, argv)
    if external is not None:
        _, external = setup_preset_cli(parser, external)
    enable_cameras_for_video(args)
    return args, list_intersection(remaining, external)


def run(profile: TaskProfile, argv: list[str] | None = None) -> None:
    """Keep process-level Torch settings local to the training session."""
    profile.register()
    args, overrides = parse_args(sys.argv[1:] if argv is None else argv)
    with scoped_torch_backend_flags(
        cuda_matmul_allow_tf32=True,
        cudnn_allow_tf32=True,
        cudnn_deterministic=False,
        cudnn_benchmark=False,
    ):
        env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, overrides=overrides)
        train(env_cfg, agent_cfg, args)


def train(env_cfg, agent_cfg, args):
    pre_launch_video_config(env_cfg, args)
    with launch_simulation(env_cfg, args), ExitStack() as cleanup:
        apply_env_overrides(args, env_cfg)
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args)
        if args.max_iterations is not None:
            agent_cfg.max_iterations = args.max_iterations
        # The launcher resolves CUDA_VISIBLE_DEVICES and the local rank.
        agent_cfg.device = env_cfg.sim.device
        rank = int(os.getenv("RANK", "0")) if args.distributed else 0
        if args.distributed and "cpu" in agent_cfg.device:
            raise ValueError("Distributed RSL-RL training requires a GPU device")
        agent_cfg.seed += rank
        env_cfg.seed = agent_cfg.seed

        root = Path("logs", "rsl_rl", agent_cfg.experiment_name).resolve()
        resume_path = None
        if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
            checkpoint = Path(agent_cfg.load_checkpoint).expanduser()
            if checkpoint.is_absolute():
                resume_path = str(checkpoint)
            else:
                resume_path = get_checkpoint_path(str(root), agent_cfg.load_run, agent_cfg.load_checkpoint)
        stamp = args.run_timestamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        print(f"Exact experiment name requested from command line: {stamp}")
        log_dir = root / (f"{stamp}_{agent_cfg.run_name}" if agent_cfg.run_name else stamp)
        rank_dir = str(log_dir / f"rank_{rank}" if rank else log_dir)
        env_cfg.log_dir = rank_dir
        apply_video_recording(env_cfg, rank_dir, args)
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg)
        env = create_isaaclab_env(args.task, env_cfg, args, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        env = wrap_sensor_capture(env, rank_dir, args)
        env = wrap_rsl_rl_env(env, agent_cfg)
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=str(log_dir))
        if args.deterministic:
            configure_seed(env_cfg.seed, torch_deterministic=True)
        runner.add_git_repo_to_log(__file__)
        if resume_path is not None:
            print(f"Loading checkpoint {resume_path}", flush=True)
            runner.load(resume_path, map_location=agent_cfg.device)
        dump_train_configs(rank_dir, env_cfg, agent_cfg)
        started = time.perf_counter()
        try:
            runner.learn(
                num_learning_iterations=agent_cfg.max_iterations,
                init_at_random_ep_len=agent_cfg.init_at_random_ep_len,
            )
        except KeyboardInterrupt:
            return
        print(f"Training time: {time.perf_counter() - started:.2f} s, output={log_dir}", flush=True)
