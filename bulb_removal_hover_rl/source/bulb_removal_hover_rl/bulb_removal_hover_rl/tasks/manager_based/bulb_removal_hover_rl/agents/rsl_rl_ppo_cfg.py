# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configuration for flight-compensating manipulation."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO defaults for arm and gripper control under platform motion."""

    init_at_random_ep_len = False
    num_steps_per_env = 64
    max_iterations = 5000
    save_interval = 50
    experiment_name = "rflyarm_hover_manipulation"
    # Joint targets receive raw Gaussian samples.  The USD/PhysX joint limits
    # remain the physical bounds; the RSL-RL wrapper does not clip actions.
    clip_actions = None
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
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
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class HoverPPORunnerCfg(PPORunnerCfg):
    """Shorter runner preset retained for task-local experiments."""

    max_iterations = 2000
    experiment_name = "rflyarm_hover_manipulation_short"


@configclass
class GraspPPORunnerCfg(PPORunnerCfg):
    """Runner preset for the intermediate reach-and-grasp curriculum."""

    max_iterations = 3000
    experiment_name = "rflyarm_hover_bulb_grasp"


__all__ = ["GraspPPORunnerCfg", "HoverPPORunnerCfg", "PPORunnerCfg"]
