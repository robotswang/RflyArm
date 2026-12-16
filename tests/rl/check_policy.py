"""CPU-only check of Lab 3.1 Gym registration and existing PPO checkpoint semantics."""

import argparse
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from learning.rl_common.profiles import FIXED, HOVER


def validate(profile, checkpoint):
    import torch
    from tensordict import TensorDict
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
    from isaaclab_tasks.utils import resolve_task_config

    profile.register()
    cfg, agent = resolve_task_config(profile.gym_id, "rsl_rl_cfg_entry_point", overrides=[])
    cfg.sim.device = agent.device = "cpu"
    fixed = profile == FIXED
    assert cfg.scene.robot.spawn.fix_root_link is fixed
    assert cfg.scene.bulb.spawn.fix_root_link is True
    actuators = list(cfg.scene.robot.actuators.values())
    assert [a.joint_effort_limit for a in actuators] == [1e4, 500.0, 1e7]
    assert [a.joint_velocity_limit for a in actuators] == [5.0, 5.0 if fixed else 1.0, 5.0]
    assert cfg.sim.dt == (1 / 60 if fixed else 1 / 100)
    assert cfg.decimation == (1 if fixed else 2)
    assert agent.num_steps_per_env == (96 if fixed else 64)
    assert agent.init_at_random_ep_len is profile.init_at_random_ep_len
    assert agent.obs_groups == {"actor": ["policy"], "critic": ["policy"]}
    if checkpoint is None:
        print(f"PASS {profile.gym_id} config only")
        return

    # Use deterministic full-size PPO observations without opening a simulator.
    inputs = torch.randn((8, profile.observation_dim), generator=torch.Generator().manual_seed(42))

    class PolicyInputs:
        num_envs = len(inputs)
        num_actions = 6
        device = "cpu"

        def get_observations(self):
            return TensorDict({"policy": inputs}, batch_size=[len(inputs)], device="cpu")

    batch = PolicyInputs()
    batch.cfg = cfg
    runner = create_rsl_rl_runner(batch, agent, inference=True)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    runner.alg.load(data, {"actor": True, "critic": True}, strict=True)
    policy = runner.get_inference_policy(device="cpu")
    weights = data["actor_state_dict"]
    with torch.inference_mode():
        actual = policy(batch.get_observations())
        expected = inputs
        # Both original RSL-RL 5.0.1 policies use three ELU hidden layers,
        # no observation normalization and an unbounded six-dimensional mean.
        for layer in (0, 2, 4, 6):
            expected = torch.nn.functional.linear(
                expected, weights[f"mlp.{layer}.weight"], weights[f"mlp.{layer}.bias"]
            )
            if layer != 6:
                expected = torch.nn.functional.elu(expected)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        assert actual.shape == (len(inputs), 6) and torch.isfinite(actual).all()
        print(f"PASS {profile.gym_id} {checkpoint.name} max_action_error={(actual-expected).abs().max().item()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path)
    parser.add_argument("--hover", type=Path)
    args = parser.parse_args()
    validate(FIXED, args.fixed)
    validate(HOVER, args.hover)


if __name__ == "__main__":
    main()
