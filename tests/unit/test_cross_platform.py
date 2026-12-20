"""Portable launch, discovery and rendering checks. No GPU or ROS graph needed."""
from pathlib import Path
import os
import sys
from unittest.mock import Mock

import pytest

from rflyarm import experiment
from rflyarm.launch import bootstrap, cli


def test_examples_are_discovered_without_a_running_simulator(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run.py", "experiment", "--list"])
    monkeypatch.setattr(cli, "isaac_paths", Mock(side_effect=AssertionError("unexpected Kit lookup")))
    assert cli.main() == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(set(lines)) == len(cli.experiment_scripts())
    for line in lines:
        chapter, exp, relative = line.split()
        assert Path(relative).parts[:2] == ("experiments", chapter)
        assert Path(relative).parent.name.startswith(exp + "_")
        assert (cli.REPO_ROOT / relative).is_file()


@pytest.mark.parametrize("windows", [True, False])
def test_experiment_passes_options(monkeypatch, windows):
    monkeypatch.setattr(cli, "WINDOWS", windows)
    monkeypatch.setattr(cli, "isaac_paths", lambda: (Path(sys.executable), None))
    opts = "experiment ch06 exp02 --headless --input".split() + ["a path/file.csv"]
    args, rest = cli.parser().parse_known_args(opts)
    argv, root, env = cli.command(args, rest)
    assert root == cli.REPO_ROOT and not env
    assert Path(argv[1]) == root / "experiments/ch06/exp02_contact_slip/run.py"
    assert argv[2:] == opts[3:]


def test_experiment_rejects_arbitrary_paths():
    args, rest = cli.parser().parse_known_args(["experiment", "../tools", "check_flight.py"])
    with pytest.raises(ValueError, match="--list"):
        cli.command(args, rest)


def test_ubuntu_client_uses_same_abi_as_kit(monkeypatch, tmp_path):
    lab = tmp_path / "lab"
    lib = lab / ".venv/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/humble/lib"
    lib.mkdir(parents=True)
    monkeypatch.setattr(bootstrap, "WINDOWS", False)
    monkeypatch.setenv("ISAACLAB_PATH", str(lab))
    monkeypatch.delenv("ISAACSIM_PATH", raising=False)
    monkeypatch.delenv("TEST_ROS_MARKER", raising=False)
    monkeypatch.setenv("PYTHONPATH", "/opt/ros/humble/lib/python3.10/site-packages")
    monkeypatch.setenv("ROS_DOMAIN_ID", "92")
    launch = Mock(return_value=0)
    monkeypatch.setattr(bootstrap, "launch_process", launch)
    with pytest.raises(SystemExit) as exc:
        bootstrap.bootstrap_ros(__file__, "TEST_ROS_MARKER", ["--headless"])
    assert exc.value.code == 0
    argv, env = launch.call_args.args
    assert argv == [str(lab / ".venv/bin/python"), str(Path(__file__).resolve()), "--headless"]
    assert env["ROS_DISTRO"] == "humble" and env["LD_LIBRARY_PATH"] == str(lib)
    assert env["ROS_DOMAIN_ID"] == "92" and "PYTHONPATH" not in env


@pytest.mark.parametrize("windows", [True, False])
def test_private_domain_does_not_inherit_foreign_discovery(monkeypatch, windows):
    monkeypatch.setattr(bootstrap, "WINDOWS", windows)
    for key in ("ROS_STATIC_PEERS", "ROS_LOCALHOST_ONLY", "ROS_AUTOMATIC_DISCOVERY_RANGE",
                "ROS_DOMAIN_ID", "RMW_IMPLEMENTATION"):
        monkeypatch.setenv(key, "stale")
    bootstrap.local_ros_domain(57)
    assert os.environ["ROS_DOMAIN_ID"] == "57"
    assert "ROS_STATIC_PEERS" not in os.environ
    if windows:
        assert os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
        assert "ROS_LOCALHOST_ONLY" not in os.environ
    else:
        assert os.environ["ROS_LOCALHOST_ONLY"] == "1"
        assert "ROS_AUTOMATIC_DISCOVERY_RANGE" not in os.environ


def test_report_selects_available_font():
    assert experiment.chinese_font(["Noto Sans CJK JP"]) == "Noto Sans CJK JP"
    assert experiment.chinese_font(["Microsoft YaHei"]) == "Microsoft YaHei"
    assert experiment.chinese_font([], "system") == "system"
