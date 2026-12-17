"""Command construction tests for the two-terminal deployment launcher."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import socket

import pytest


def _load_launcher():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_act_deployment.py"
    spec = importlib.util.spec_from_file_location("bulb_removal_il_run_act_deployment", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_builds_conda_server_and_ros_client_commands() -> None:
    module = _load_launcher()
    args = module.build_parser().parse_args(["--checkpoint", "/tmp/model"])

    server = module.build_server_command(args)
    ros = module.build_ros_command(args)

    assert server[:6] == [
        str(module.CONDA_EXE),
        "run",
        "-s",
        "-n",
        "lerobot",
        "python",
    ]
    assert "bulb_removal_il.inference.server" in server
    assert "--execute" not in ros[-1]
    assert "--dry-run" not in ros[-1]
    assert "source /opt/ros/humble/setup.bash" in ros[-1]
    assert "--stop-after-rotation-deg 30.0" in ros[-1]
    assert "--observation-timeout-s 30.0" in ros[-1]
    # The simplified client no longer takes a startup gate.
    assert "--startup-timeout-s" not in ros[-1]


def test_execute_steps_defaults_to_checkpoint_n_action_steps(tmp_path) -> None:
    """A truncated chunk can strand the policy, so mirror the trained value."""

    module = _load_launcher()
    pretrained = tmp_path / "pretrained_model"
    pretrained.mkdir()
    (pretrained / "config.json").write_text('{"n_action_steps": 100}', encoding="utf-8")
    assert module.resolve_execute_steps(tmp_path) == 100

    (pretrained / "config.json").write_text('{"n_action_steps": 0}', encoding="utf-8")
    with pytest.raises(ValueError, match="n_action_steps"):
        module.resolve_execute_steps(tmp_path)

    args = module.build_parser().parse_args(["--checkpoint", str(tmp_path)])
    assert args.execute_steps is None


def test_launcher_has_no_control_mode_switch() -> None:
    module = _load_launcher()

    with pytest.raises(SystemExit):
        module.build_parser().parse_args(["--checkpoint", "/tmp/model", "--execute"])
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(["--checkpoint", "/tmp/model", "--dry-run"])


def test_socket_preparation_rejects_non_socket(tmp_path: Path) -> None:
    module = _load_launcher()
    endpoint = tmp_path / "act.sock"
    endpoint.write_text("owned by user", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-socket"):
        module.prepare_socket_path(endpoint)
    assert endpoint.read_text(encoding="utf-8") == "owned by user"


def test_socket_preparation_rejects_active_listener(tmp_path: Path) -> None:
    module = _load_launcher()
    endpoint = tmp_path / "act.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(str(endpoint))
    except PermissionError:
        listener.close()
        pytest.skip("sandbox prohibits Unix socket bind")
    listener.listen(1)
    try:
        with pytest.raises(RuntimeError, match="active ACT service"):
            module.prepare_socket_path(endpoint)
        assert endpoint.exists()
    finally:
        listener.close()
        endpoint.unlink()


def test_socket_preparation_removes_stale_listener(tmp_path: Path) -> None:
    module = _load_launcher()
    endpoint = tmp_path / "act.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(str(endpoint))
    except PermissionError:
        listener.close()
        pytest.skip("sandbox prohibits Unix socket bind")
    listener.close()

    module.prepare_socket_path(endpoint)

    assert not endpoint.exists()
