import subprocess
import sys
from pathlib import Path

import pytest

from rflyarm.launch.cli import command, parser
from rflyarm.launch.process import SIMULATION_LAUNCHER
from rflyarm.core.assets import REPO_ROOT


@pytest.mark.parametrize(
    "options,target",
    [
        ("sim --scenario fixed --no-lidar", "simulation/run_simulation.py"),
        ("sim --scenario hover --viz none", "bulb_removal_hover_il/scripts/run_hover_only.py"),
        ("task remove-bulb --fixed", "tasks/bulb_removal/remove_bulb.py"),
        ("il collect --mode fixed", "bulb_removal_il/scripts/record_fixed_dataset.py"),
        ("il deploy --mode hover --checkpoint example", "bulb_removal_hover_il/scripts/run_hover_act_deployment.py"),
        ("rl train --mode fixed", "bulb_removal_rl/scripts/rsl_rl/train.py"),
        ("rl play --mode hover", "bulb_removal_hover_rl/scripts/rsl_rl/play.py"),
    ],
)
def test_dispatch(options, target):
    args, rest = parser().parse_known_args(options.split())
    argv, cwd, env = command(args, rest)
    script = next(Path(item) for item in argv if item.endswith(".py"))
    assert cwd / script == REPO_ROOT / target
    assert (cwd / script).is_file()
    if rest:
        assert argv[-len(rest) :] == rest
    if args.cmd == "sim":
        assert env["RFLYARM_REMOVE_BULB_FIXED_PLATFORM"] == ("1" if "fixed" in options else "0")


def test_import_has_no_process_or_kit_side_effect():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from simulation import run_simulation; "
            "from tasks.bulb_removal import remove_bulb; "
            "assert 'isaaclab' not in sys.modules and 'rclpy' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        timeout=10,
        check=True,
    )


def test_isaac_venv_and_ros_are_isolated(monkeypatch, tmp_path):
    from rflyarm.launch import bootstrap

    lab = tmp_path / "IsaacLab"
    python = lab / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    sim = lab / ".venv/lib/python3.12/site-packages/isaacsim"
    lib = sim / "exts/isaacsim.ros2.core/humble/lib"
    lib.mkdir(parents=True)
    monkeypatch.setenv("ISAACLAB_PATH", str(lab))
    monkeypatch.delenv("ISAACSIM_PATH", raising=False)
    monkeypatch.delenv(bootstrap.ISAAC_MARKER, raising=False)
    for key in ["PYTHONPATH", "LD_LIBRARY_PATH", "ROS_DISTRO", "VIRTUAL_ENV", "CONDA_PREFIX"]:
        monkeypatch.setenv(key, "host")
    monkeypatch.setenv("ROS_DOMAIN_ID", "167")
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    assert bootstrap.isaac_paths() == (python, sim)
    rl = bootstrap.isaac_environment()
    assert not {"ROS_DISTRO", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH"} & rl.keys()
    calls = []
    monkeypatch.setattr(bootstrap.os, "execve", lambda *args: calls.append(args))
    bootstrap.bootstrap_isaac(SIMULATION_LAUNCHER)
    (executable, argv, env), = calls
    assert executable == python
    assert argv == [str(python), str(REPO_ROOT / "simulation/run_simulation.py")]
    assert env["LD_LIBRARY_PATH"] == str(lib)
    assert env["RMW_IMPLEMENTATION"] == "rmw_fastrtps_cpp"
    assert env["ROS_DISTRO"] == "humble"
    assert env["ROS_DOMAIN_ID"] == "167" and env["ROS_LOCALHOST_ONLY"] == "1"
    assert env["ISAACSIM_PATH"] == str(sim)
    assert env[bootstrap.ISAAC_MARKER] == "1"
    assert "PYTHONPATH" not in env


def test_explicit_sim_path_and_missing_bridge(monkeypatch, tmp_path):
    from rflyarm.launch.bootstrap import isaac_environment, isaac_paths

    monkeypatch.setenv("ISAACSIM_PATH", str(tmp_path))
    assert isaac_paths()[1] == tmp_path
    with pytest.raises(FileNotFoundError, match="Humble"):
        isaac_environment(ros=True)
