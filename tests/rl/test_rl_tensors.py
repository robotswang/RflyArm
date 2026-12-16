"""CPU regression checks for reward and vectorized validation behavior."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from learning.rl_common.reward_math import alignment_reward, approach_reward, rotation_milestones
from learning.rl_common.smoke import check_steps


def test_reward_kernels_preserve_strict_thresholds():
    angle = torch.tensor([1.0, 1.1, 20.0, 20.1, 30.0, 30.1, 45.0])
    mask = torch.tensor([True] * 6 + [False])
    assert rotation_milestones(angle, mask, 30.0).tolist() == [0.0, 0.5, 0.5, 1.5, 1.5, 2.5, 0.0]
    displacement = torch.tensor([[0.0, 0.0, 0.0], [0.0, 3.0, 4.0]])
    torch.testing.assert_close(
        approach_reward(displacement, 5.0), torch.tensor([1.0, np.exp(-1)], dtype=torch.float32)
    )
    with pytest.raises(ValueError):
        approach_reward(displacement, 0.0)
    scores = alignment_reward(torch.tensor([1.1, 0.0, -1.1]))
    assert 1.0 > scores[0] > scores[1] == 0.5 > scores[2] > 0.0


class _CpuEnv:
    def __init__(self):
        self.unwrapped = self
        self.action_space = SimpleNamespace(shape=(2, 6))
        self.episode_length_buf = torch.zeros(2, dtype=torch.long)
        self.device = "cpu"
        self.step_dt = 0.02
        self.reward_manager = SimpleNamespace(active_terms=["rate"], _step_reward=torch.ones(2, 1))

    def reset(self, env_ids=None):
        self.episode_length_buf[env_ids] = 0
        return {"policy": torch.zeros((2, 23))}, {}

    def step(self, actions):
        self.episode_length_buf += 1
        done = torch.zeros(2, dtype=torch.bool)
        return {"policy": torch.ones((2, 23))}, torch.full((2,), self.step_dt), done, done, {}


def test_smoke_partial_reset_and_trace(tmp_path):
    env = _CpuEnv()
    trace = tmp_path / "smoke.npz"
    check_steps(env, num_envs=2, observation_dim=23, steps=4, trace=trace)
    assert env.episode_length_buf.tolist() == [2, 4]
    with np.load(trace) as arrays:
        assert arrays["obs"].shape == (4, 2, 23)
        assert np.all(arrays["actions"][:2] == 0)
        assert np.any(arrays["actions"][2:] != 0)
        assert arrays["reward_names"].tolist() == ["rate"]
        np.testing.assert_allclose(arrays["rewards"], arrays["reward_terms"].sum(-1))
