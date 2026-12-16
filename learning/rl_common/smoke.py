"""Bounded Isaac Lab checks, without training, checkpoint loading or policy export.

From the repository root, use Isaac Lab's Python:
    python -m learning.rl_common.smoke --task Isaac-RFlyArm-BulbRemoval-v0 --viz none
    python -m learning.rl_common.smoke --task Isaac-RFlyArm-BulbRemoval-Hover-v0 --viz none
"""

import argparse
import sys
import traceback
from pathlib import Path

from .profiles import TASKS


def check_steps(env, *, num_envs, observation_dim, steps, trace=None):
    """Exercise zero/random actions and an indexed reset on the live device."""
    import torch

    base = env.unwrapped
    if env.action_space.shape != (num_envs, 6):
        raise RuntimeError(f"Unexpected batched action shape {env.action_space.shape}")
    observations, _ = env.reset()
    expected = (num_envs, observation_dim)
    if observations["policy"].shape != expected:
        raise RuntimeError(f"Expected policy shape {expected}, got {observations['policy'].shape}")
    actions = torch.zeros(env.action_space.shape, device=base.device)
    generator = torch.Generator(device=base.device).manual_seed(42)
    records = []
    with torch.inference_mode():
        for step in range(steps):
            if step == steps // 2:
                previous = base.episode_length_buf.clone()
                ids = torch.tensor([0], dtype=torch.int32, device=base.device)
                base.reset(env_ids=ids)
                previous[0] = 0
                if not torch.equal(previous, base.episode_length_buf):
                    raise RuntimeError("Indexed reset changed unrelated episode lengths")
            if step >= steps // 2:
                actions.uniform_(-1.0, 1.0, generator=generator)
            observations, rewards, terminated, truncated, _ = env.step(actions)
            policy = observations["policy"]
            if policy.shape != expected or not torch.isfinite(policy).all():
                raise RuntimeError(f"Invalid policy observations at step {step}")
            if any(tensor.shape != (num_envs,) for tensor in (rewards, terminated, truncated)):
                raise RuntimeError(f"Unexpected reward or termination shape at step {step}")
            if not torch.isfinite(rewards).all():
                raise RuntimeError(f"Non-finite rewards at step {step}")
            if trace is not None:
                # Isaac Lab stores weighted reward rates. Convert to per-step contributions.
                terms = base.reward_manager._step_reward * base.step_dt
                records.append(
                    {
                        name: value.detach().cpu().numpy().copy()
                        for name, value in (
                            ("actions", actions),
                            ("obs", policy),
                            ("rewards", rewards),
                            ("terminated", terminated),
                            ("truncated", truncated),
                            ("dones", terminated | truncated),
                            ("reward_terms", terms),
                        )
                    }
                )
    if trace is not None:
        import numpy as np

        arrays = {key: np.stack([record[key] for record in records]) for key in records[0]}
        np.savez(trace, reward_names=np.asarray(base.reward_manager.active_terms), **arrays)


def benchmark(env, *, steps: int, num_envs: int):
    """Measure warmed simulation steps without per-step validation or export."""
    import time
    import torch

    device = torch.device(env.unwrapped.device)
    actions = torch.zeros(env.action_space.shape, device=device)
    generator = torch.Generator(device=device).manual_seed(42)
    env.reset()
    with torch.inference_mode():
        for _ in range(32):
            env.step(actions)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for _ in range(steps):
            env.step(actions.uniform_(-1.0, 1.0, generator=generator))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        print(f"BENCH {num_envs * steps / elapsed:.1f} env steps/s, elapsed={elapsed:.3f}s", flush=True)
        if device.type == "cuda":
            print(
                f"Peak Torch allocated {torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB",
                flush=True,
            )


def main():
    import gymnasium as gym
    from isaaclab_tasks.utils import (
        add_launcher_args,
        launch_simulation,
        resolve_task_config,
        setup_preset_cli,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--num_envs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument(
        "--trace", type=Path, help="Save per-step observations and reward components to .npz"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Also time a separate warm rollout without per-step host checks",
    )
    add_launcher_args(parser)
    args, remaining = setup_preset_cli(parser)
    if args.num_envs < 1 or args.steps < 2:
        parser.error("Require --num_envs >= 1 and --steps >= 2")
    sys.argv = [sys.argv[0], *remaining]
    profile = TASKS[args.task]
    profile.register()
    cfg, _ = resolve_task_config(args.task, "")
    with launch_simulation(cfg, args):
        cfg.scene.num_envs = args.num_envs
        cfg.seed = 42
        if args.device is not None:
            cfg.sim.device = args.device
        env = gym.make(args.task, cfg=cfg)
        try:
            check_steps(
                env,
                num_envs=args.num_envs,
                observation_dim=profile.observation_dim,
                steps=args.steps,
                trace=args.trace,
            )
            if args.benchmark:
                benchmark(env, steps=args.steps, num_envs=args.num_envs)
            print(
                f"PASS {args.task}: {args.num_envs} envs, {args.steps} steps, "
                f"{profile.observation_dim} observations",
                flush=True,
            )
        except Exception:
            traceback.print_exc()
            sys.stderr.flush()
            raise
        finally:
            env.close()


if __name__ == "__main__":
    main()
