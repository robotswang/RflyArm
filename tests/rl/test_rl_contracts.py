"""Check compatibility without importing Kit or loading a model checkpoint."""

import argparse
import runpy
from types import SimpleNamespace

import pytest

from learning.rl_common.assets import RFLYARM_USD, TARGET_BULB_USD
from learning.rl_common.cli_args import add_rsl_rl_args, update_rsl_rl_cfg
from learning.rl_common.profiles import FIXED, HOVER, TASKS
from rflyarm.core import robot_spec
from rflyarm.core.assets import REPO_ROOT


@pytest.mark.parametrize("profile", (FIXED, HOVER))
def test_cli_checkpoint_compatibility(profile):
    # The extension paths are public entry points used by Isaac Lab's launchers.
    script = REPO_ROOT / profile.package / "scripts/rsl_rl/cli_args.py"
    local = runpy.run_path(str(script))
    assert local["add_rsl_rl_args"] is add_rsl_rl_args
    parser = argparse.ArgumentParser()
    add_rsl_rl_args(parser)
    args = parser.parse_args(
        [
            "--resume",
            "--load_run",
            "my_run",
            "--checkpoint",
            "model_50.pt",
            "--logger",
            "wandb",
            "--log_project_name",
            "project",
        ]
    )
    cfg = update_rsl_rl_cfg(SimpleNamespace(), args)
    assert cfg.resume and cfg.load_run == "my_run" and cfg.load_checkpoint == "model_50.pt"
    assert cfg.logger == "wandb" and cfg.wandb_project == "project"


def test_task_contracts():
    assert TASKS["Isaac-RFlyArm-BulbRemoval-v0"] == FIXED
    assert TASKS["Isaac-RFlyArm-BulbRemoval-Hover-v0"] == HOVER
    assert (FIXED.observation_dim, FIXED.init_at_random_ep_len) == (23, True)
    assert (HOVER.observation_dim, HOVER.init_at_random_ep_len) == (38, False)
    assert RFLYARM_USD.is_file() and TARGET_BULB_USD.is_file()


def test_hover_actuator_profile():
    # Isolate the plain Python constants from the extension registration that requires Kit.
    extension = REPO_ROOT / HOVER.package / "source" / HOVER.package / HOVER.package
    spec = runpy.run_path(str(extension / "tasks/manager_based" / HOVER.package / "mdp/spec.py"))
    assert spec["WRENCH_ALLOCATION_MATRIX"] == robot_spec.ALLOCATION_MATRIX[2:]
    assert spec["ROTOR_NAMES"] == tuple(robot_spec.ROTOR_NAMES)
    assert spec["GRIPPER_TARGET_SLEW_RAD_S"] == 5.0
    convert = spec["gripper_angle_rad_to_normalized"]
    end = robot_spec.GRIPPER_MAX_ANGLE_RAD
    assert convert(end + 4e-5) == 1.0
    with pytest.raises(ValueError):
        convert(end + 6e-5)
