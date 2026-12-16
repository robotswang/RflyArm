"""Cross-environment checks with synthetic messages and temporary model metadata."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for task in ("bulb_removal_il", "bulb_removal_hover_il"):
    src = str(ROOT / task / "src")
    if src not in sys.path:
        sys.path.insert(0, src)

from bulb_removal_il import ipc as fixed_ipc
from bulb_removal_il.inference import server as fixed
from bulb_removal_hover_il import ipc as hover_ipc
from bulb_removal_hover_il.inference import server as hover
from bulb_removal_hover_il.ros_observation import TimestampFrameJoiner, build_state
from learning.il_common.checkpoints import export_contract, policy_config_directory
from learning.il_common.contract import ACTION_NAMES, IMAGE_KEYS, STATE_KEY


def _model(root, task):
    model = root / "pretrained_model"
    model.mkdir()
    for name in task.REQUIRED_CHECKPOINT_FILES:
        (model / name).touch()
    data = root / "demonstrations"
    (data / "meta").mkdir(parents=True)
    info = {
        "robot_type": task.ROBOT_TYPE,
        "fps": 50,
        "features": {
            name: {"shape": [len(fields)], "names": list(fields)}
            for name, fields in ((STATE_KEY, task.STATE_NAMES), ("action", ACTION_NAMES))
        },
    }
    (data / "meta/info.json").write_text(json.dumps(info))
    (model / "train_config.json").write_text(json.dumps({"dataset": {"root": str(data)}}))
    return model, data


@pytest.mark.parametrize("task", [fixed, hover])
def test_export_and_relocate_act_contract(tmp_path, task):
    model, data = _model(tmp_path, task)
    task.validate_checkpoint_dataset_contract(task.resolve_checkpoint(tmp_path))
    metadata = export_contract(tmp_path)
    with pytest.raises(FileExistsError):
        export_contract(model)
    data.rename(tmp_path / "offline_data")
    moved = model.rename(tmp_path / "copied_model")
    task.validate_checkpoint_dataset_contract(moved)
    # Same shape but different joint order would silently corrupt controls.
    metadata = moved / metadata.name
    contract = json.loads(metadata.read_text())
    contract["features"]["action"]["names"].reverse()
    metadata.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="field order"):
        task.validate_checkpoint_dataset_contract(moved)


def test_hover_rejects_legacy_12d_state_and_mismatched_sidecar(tmp_path):
    model, data = _model(tmp_path, hover)
    export_contract(model)
    info_file = data / "meta/info.json"
    info = json.loads(info_file.read_text())
    info["features"][STATE_KEY]["shape"] = [12]
    info_file.write_text(json.dumps(info))
    (model / "train_config.json").write_text(json.dumps({"dataset": {"root": str(data)}}, indent=2))
    with pytest.raises(ValueError, match="training configuration"):
        hover.validate_checkpoint_dataset_contract(model)
    (model / "rflyarm_contract.json").unlink()
    with pytest.raises(ValueError, match="shape"):
        hover.validate_checkpoint_dataset_contract(model)


def test_fixed_legacy_without_training_config(tmp_path):
    model, _ = _model(tmp_path, fixed)
    (model / "train_config.json").unlink()
    fixed.validate_checkpoint_dataset_contract(fixed.resolve_checkpoint(tmp_path))
    with pytest.raises(FileNotFoundError):
        hover.resolve_checkpoint(tmp_path)


def test_hover_frame_cursor_never_rewinds_after_late_duplicate():
    joiner = TimestampFrameJoiner()
    streams = ("pose", "joint_state", "drone_velocity", *IMAGE_KEYS)
    for stamp in (40, 10, 20, 60):
        sample = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=stamp)))
        for stream in streams:
            assert joiner.add(stream, sample)
        ready = joiner.peek_ready()
        if stamp in (10, 20):
            assert ready is None
        else:
            assert ready[0] == stamp
            joiner.mark_emitted(stamp)


def test_map_and_body_feedback_produce_identical_hover_state():
    vector = lambda x, y, z: SimpleNamespace(x=x, y=y, z=z)
    pose = SimpleNamespace(
        pose=SimpleNamespace(
            position=vector(0, 0, 0),
            orientation=SimpleNamespace(x=0, y=0, z=2**-0.5, w=2**-0.5),
        )
    )
    joints = SimpleNamespace(name=ACTION_NAMES, position=[0.0] * 6)

    def observe(frame_id, angular):
        message = SimpleNamespace(
            header=SimpleNamespace(frame_id=frame_id),
            twist=SimpleNamespace(linear=vector(1, 2, 3), angular=angular),
        )
        return build_state(pose, joints, hover_position=(0, 0, 0), velocity_message=message)

    state = observe("map", vector(0, 1, 0))
    assert state.shape == (18,)
    np.testing.assert_allclose(state, observe("flight_base", vector(1, 0, 0)), atol=1e-6)
    np.testing.assert_allclose(state[6:12], [1, 2, 3, 1, 0, 0], atol=1e-6)


def test_fixed_hover_share_local_frame_protocol():
    client, server = socket.socketpair()
    with client, server:
        hover_ipc.send_message(client, {"state": np.arange(18, dtype=np.float32)})
        np.testing.assert_equal(fixed_ipc.recv_message(server)["state"], np.arange(18))
        fixed_ipc.send_message(server, {"ok": True})
        assert hover_ipc.recv_message(client) == {"ok": True}


@pytest.mark.parametrize("task", ["bulb_removal_il", "bulb_removal_hover_il"])
def test_standalone_server_uses_only_task_src_and_lightweight_imports(tmp_path, task):
    command = (
        f"import sys, {task}.inference.server; "
        "assert not {'torch', 'lerobot', 'rclpy', 'isaaclab'}.intersection(sys.modules)"
    )
    subprocess.run(
        [sys.executable, "-B", "-c", command],
        env={**os.environ, "PYTHONPATH": str(ROOT / task / "src")},
        cwd=tmp_path,
        check=True,
    )


def test_deployment_processes_use_isolated_environment(tmp_path, monkeypatch):
    from learning.il_common import deployment

    monkeypatch.setenv("PYTHONPATH", "/opt/ros/humble")
    monkeypatch.setenv("ROS_DISTRO", "humble")
    env = deployment.deployment_environment(tmp_path)
    assert "ROS_DISTRO" not in env
    assert env["PYTHONPATH"] == str(tmp_path)
    assert os.environ["ROS_DISTRO"] == "humble"


def test_failed_act_startup_stops_server_before_ros_launch(tmp_path, monkeypatch):
    from learning.il_common import deployment

    started = []
    cleaned = []

    def popen(command, **kwargs):
        started.append(command)
        assert kwargs["start_new_session"]
        return SimpleNamespace(poll=lambda: 1)

    monkeypatch.setattr(deployment.subprocess, "Popen", popen)
    monkeypatch.setattr(deployment, "terminate_process", cleaned.append)
    with pytest.raises(RuntimeError, match="before becoming ready"):
        deployment.run_deployment(
            server_command=["model"],
            ros_command=["ros"],
            project_root=tmp_path,
            socket_path=tmp_path / "test.sock",
            timeout_s=1.0,
            environment={},
        )
    assert started == [["model"]]
    assert cleaned[0] is None and cleaned[1].poll() == 1


def test_typed_policy_uses_original_directory_without_training_metadata(tmp_path):
    (tmp_path / "config.json").write_text('{"type": "act"}')
    with policy_config_directory(tmp_path) as source:
        assert source == tmp_path


def test_missing_type_uses_matching_training_policy_only_during_config_load(tmp_path):
    config = {"chunk_size": 100, "input_features": {"state": {"shape": [6]}}}
    policy = {"type": "act", **config}
    original = json.dumps(config)
    (tmp_path / "config.json").write_text(original)
    (tmp_path / "train_config.json").write_text(json.dumps({"policy": policy}))
    with policy_config_directory(tmp_path) as source:
        assert source != tmp_path
        assert json.loads((source / "config.json").read_text()) == policy
    assert not source.exists()
    assert (tmp_path / "config.json").read_text() == original


@pytest.mark.parametrize(
    "policy",
    [
        None,
        {"chunk_size": 100},
        {"type": "diffusion", "chunk_size": 100},
        {"type": "act", "chunk_size": 50},
        {"type": "act", "chunk_size": 100, "n_obs_steps": 2},
    ],
)
def test_missing_type_rejects_unverified_or_mismatched_policy(tmp_path, policy):
    (tmp_path / "config.json").write_text('{"chunk_size": 100}')
    if policy is not None:
        (tmp_path / "train_config.json").write_text(json.dumps({"policy": policy}))
    with pytest.raises(ValueError, match="train_config.json"):
        with policy_config_directory(tmp_path):
            pytest.fail("unverified configuration reached policy loader")
