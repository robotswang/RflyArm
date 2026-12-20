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
        ("sim --scenario hover --viz none", "simulation/hover/launcher.py"),
        ("task remove-bulb --fixed", "tasks/bulb_removal/remove_bulb.py"),
        ("sim --viz none --no-cameras", "simulation/run_simulation.py"),
        ("task remove-bulb --viz none --fixed-remove-once", "tasks/bulb_removal/remove_bulb.py"),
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
    if args.cmd == "task" and args.viz:
        assert env == {"RFLYARM_VIZ": args.viz}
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

    monkeypatch.setattr(bootstrap, "WINDOWS", False)
    monkeypatch.delenv("RFLYARM_NO_ROS", raising=False)
    lab = tmp_path / "IsaacLab"
    python = lab / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    if sys.platform == "win32":
        python.touch()  # Avoid requiring Developer Mode for a Unix layout fixture.
    else:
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
    plain = bootstrap.isaac_environment()
    assert not {"ROS_DISTRO", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH"} & plain.keys()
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
    with pytest.raises(FileNotFoundError, match="Jazzy" if sys.platform == "win32" else "Humble"):
        isaac_environment(ros=True)


def test_windows_isaac_and_task_use_the_same_jazzy(monkeypatch, tmp_path):
    import os
    from rflyarm.launch import bootstrap

    monkeypatch.setattr(bootstrap, "WINDOWS", True)
    lab = tmp_path / "Isaac Lab"
    monkeypatch.setenv("ISAACLAB_PATH", str(lab))
    monkeypatch.delenv("ISAACSIM_PATH", raising=False)
    monkeypatch.setenv("ROS_DOMAIN_ID", "101")
    monkeypatch.setenv("ROS_DISTRO", "humble")
    monkeypatch.setenv("PYTHONPATH", "host")
    python = lab / ".venv/Scripts/python.exe"
    sim = lab / ".venv/Lib/site-packages/isaacsim"
    assert bootstrap.isaac_paths() == (python, sim)
    assert "ROS_DISTRO" not in bootstrap.isaac_environment()
    prefix = sim / "exts/isaacsim.ros2.core/jazzy"
    (prefix / "lib").mkdir(parents=True)
    (prefix / "rclpy/rclpy").mkdir(parents=True)
    for dll in ("rcl.dll", "rmw_fastrtps_cpp.dll"):
        (prefix / "lib" / dll).touch()
    calls = []

    def capture(argv, env):
        calls.append((argv, env))
        return 42

    monkeypatch.setattr(bootstrap, "launch_process", capture)
    monkeypatch.delenv("TEST_TASK_BOOTSTRAPPED", raising=False)
    with pytest.raises(SystemExit) as exit_code:
        bootstrap.bootstrap_ros(__file__, "TEST_TASK_BOOTSTRAPPED", ["--fixed"])
    assert exit_code.value.code == 42
    (argv, env), = calls
    assert argv == [str(python), str(Path(__file__).resolve()), "--fixed"]
    assert env["ROS_DISTRO"] == "jazzy"
    assert env["RMW_IMPLEMENTATION"] == "rmw_fastrtps_cpp"
    assert env["ROS_DOMAIN_ID"] == "101"
    assert env["AMENT_PREFIX_PATH"] == str(prefix)
    assert env["PATH"].split(os.pathsep)[0] == str(prefix / "lib")
    assert "PYTHONPATH" not in env


def test_windows_child_exit_and_signal_restoration(monkeypatch):
    import signal
    from unittest.mock import Mock
    from rflyarm.launch import bootstrap

    monkeypatch.setattr(bootstrap, "WINDOWS", True)
    monkeypatch.setattr(signal, "SIGBREAK", 21, raising=False)
    handler = Mock(return_value=signal.SIG_DFL)
    monkeypatch.setattr(signal, "signal", handler)
    monkeypatch.setattr(subprocess, "call", lambda argv, env: 17)
    assert bootstrap.launch_process(["python.exe"], {}) == 17
    assert [call.args for call in handler.call_args_list] == [
        (21, signal.SIG_IGN), (21, signal.SIG_DFL)
    ]


@pytest.mark.parametrize("windows", [True, False])
def test_public_commands(monkeypatch, windows):
    from rflyarm.launch import cli

    monkeypatch.setattr(cli, "WINDOWS", windows)
    public = parser()._subparsers._group_actions[0].choices
    assert set(public) == {"sim", "task", "doctor", "test", "probe", "check-flight", "experiment"}


@pytest.mark.parametrize("tool", ["test", "probe", "check-flight"])
def test_ros_tools_share_the_project_environment(monkeypatch, tool):
    from rflyarm.launch import cli

    monkeypatch.setattr(cli, "WINDOWS", True)
    args, rest = parser().parse_known_args([tool])
    argv, cwd, env = command(args, rest)
    assert argv == [str(cli.isaac_paths()[0]), "-m", "rflyarm.launch.ros_tools", tool]
    assert cwd == REPO_ROOT and env == {}
