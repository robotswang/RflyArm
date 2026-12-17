# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # Match the local Isaac-Open-Drawer-Franka default.
    init_at_random_ep_len = True
    num_steps_per_env = 96
    # Match the local Isaac-Open-Drawer-Franka default.
    max_iterations = 400
    save_interval = 50
    # Must match the directory under logs/rsl_rl/ that actually holds the runs.
    # play.py falls back to this value whenever --experiment_name is omitted, so
    # a mismatch here makes --load_run resolve against a non-existent directory.
    experiment_name = "bulb_removal_30deg"
    # Match Open Drawer: leave Gaussian actions unbounded in the RSL-RL
    # wrapper. JointPositionAction applies q_default + action (radians), while
    # the articulation and PhysX enforce the physical joint limits.
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=1.0e-3,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.02,
        max_grad_norm=1.0,
    )
