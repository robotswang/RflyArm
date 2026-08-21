# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registration for independently stabilized RFlyArm bulb removal."""

import gymnasium as gym

from . import agents


gym.register(
    id="Isaac-RFlyArm-BulbRemoval-Hover-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bulb_removal_hover_rl_env_cfg:BulbRemovalHoverRlEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


__all__ = []
