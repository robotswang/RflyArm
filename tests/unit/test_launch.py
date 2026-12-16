import subprocess
import sys
from pathlib import Path

import pytest

from rflyarm.launch.cli import command, parser
from rflyarm.core.assets import REPO_ROOT


@pytest.mark.parametrize(
    "options,target",
    [
        ("sim --scenario fixed --no-lidar", "run_simulation.py"),
        ("sim --scenario hover --viz none", "run_hover_only.py"),
        ("task remove-bulb --fixed", "remove_bulb.py"),
        ("il collect --mode fixed", "record_fixed_dataset.py"),
        ("il deploy --mode hover --checkpoint example", "run_hover_act_deployment.py"),
        ("rl train --mode fixed", "train.py"),
        ("rl play --mode hover", "play.py"),
    ],
)
def test_dispatch(options, target):
    args, rest = parser().parse_known_args(options.split())
    argv, cwd, env = command(args, rest)
    script = next(Path(item) for item in argv if item.endswith(".py"))
    assert script.name == target and (cwd / script).is_file()
    if rest:
        assert argv[-len(rest) :] == rest
    if args.cmd == "sim":
        assert env["RFLYARM_REMOVE_BULB_FIXED_PLATFORM"] == ("1" if "fixed" in options else "0")


def test_import_has_no_process_or_kit_side_effect():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import remove_bulb, run_simulation, sys; "
            "assert 'isaaclab' not in sys.modules and 'rclpy' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        timeout=10,
        check=True,
    )
