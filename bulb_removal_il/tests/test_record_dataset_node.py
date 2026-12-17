"""Smoke tests for the ROS 2 truth collector helpers."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _load_recorder():
    path = Path(__file__).resolve().parents[1] / "scripts" / "record_dataset_node.py"
    spec = importlib.util.spec_from_file_location("bulb_removal_il_record_dataset_node", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_joint_state_helpers_keep_gripper_semantics() -> None:
    module = _load_recorder()
    message = SimpleNamespace(
        name=[
            "arm_joint1",
            "arm_joint2",
            "arm_joint3",
            "arm_joint5",
            "arm_joint6",
            "gripper",
        ],
        position=[0.1, -0.2, 0.3, -0.4, 0.5, 1.0],
    )
    state = module._state_from_joint_state(message)
    action = module._action_from_joint_state(message, gripper_command=-1.0)

    assert state.dtype.name == "float32"
    assert state[-1] == pytest.approx(math.pi / 6.0)
    assert action[-1] == -1.0
    assert action[:5].tolist() == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5])


def _header(stamp_ns: int) -> SimpleNamespace:
    return SimpleNamespace(
        stamp=SimpleNamespace(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)
    )


def test_joiner_requires_exact_joint_and_two_image_timestamps() -> None:
    module = _load_recorder()
    joiner = module.TimestampFrameJoiner()
    joint = SimpleNamespace(header=_header(20), name=[], position=[])
    head = SimpleNamespace(header=_header(20))
    hand_wrong_stamp = SimpleNamespace(header=_header(21))
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    joiner.add_joint(joint, gripper_command=-1.0)
    joiner.add_image(module.HEAD_IMAGE_KEY, head, image)
    assert joiner.pop_ready() is None

    joiner.add_image(module.HAND_IMAGE_KEY, hand_wrong_stamp, image)
    assert joiner.pop_ready() is None

    hand = SimpleNamespace(header=_header(20))
    joiner.add_image(module.HAND_IMAGE_KEY, hand, image)
    ready = joiner.pop_ready()
    assert ready is not None
    timestamp_ns, message, images, command = ready
    assert timestamp_ns == 20
    assert message is joint
    assert set(images) == set(module.IMAGE_KEYS)
    assert command == -1.0
    # The same timestamp has been consumed and cannot be emitted twice.
    assert joiner.pop_ready() is None


def test_joiner_can_peek_until_action_command_is_available() -> None:
    module = _load_recorder()
    joiner = module.TimestampFrameJoiner()
    joint = SimpleNamespace(header=_header(0), name=[], position=[])
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    joiner.add_joint(joint)
    for image_key in module.IMAGE_KEYS:
        joiner.add_image(image_key, SimpleNamespace(header=_header(0)), image)

    ready = joiner.peek_ready()
    assert ready is not None
    assert joiner.peek_ready() is not None
    joiner.mark_emitted(ready[0])
    assert joiner.pop_ready() is None


def test_parser_requires_completion_marker(tmp_path: Path) -> None:
    module = _load_recorder()
    marker = tmp_path / "completion.json"
    args = module.build_parser().parse_args(["--completion-marker", str(marker)])
    assert args.episodes == 1
    assert args.completion_marker == marker
    assert module.INITIAL_GRIPPER_COMMAND == 1.0


def test_completion_marker_waits_for_final_success(tmp_path: Path) -> None:
    module = _load_recorder()
    marker = tmp_path / "completion.json"
    marker.write_text(
        '{"schema":"rflyarm_il_fixed_remove_once_completion_v1",'
        '"status":"running","final_rotation_rad":0.60}\n',
        encoding="utf-8",
    )
    assert module._read_completion_marker(marker) is None

    marker.write_text(
        '{"schema":"rflyarm_il_fixed_remove_once_completion_v1",'
        '"status":"success","final_rotation_rad":0.62,'
        '"simulation_time_ns":123}\n',
        encoding="utf-8",
    )
    result = module._read_completion_marker(marker)
    assert result is not None
    assert result.status == "success"
    assert result.final_rotation_rad == pytest.approx(0.62)
    assert result.simulation_time_ns == 123


def test_completion_tail_waits_for_final_synchronized_frame() -> None:
    module = _load_recorder()
    result = module.CompletionResult("success", 0.62, 200, None)

    assert not module._completion_tail_is_drained(
        result,
        last_sample_ns=199,
        completion_seen_at=10.0,
        last_frame_at=10.4,
        now=10.5,
    )
    assert module._completion_tail_is_drained(
        result,
        last_sample_ns=200,
        completion_seen_at=10.0,
        last_frame_at=10.4,
        now=10.5,
    )


def test_measured_action_does_not_retroactively_label_uncommanded_frames() -> None:
    module = _load_recorder()
    message = SimpleNamespace(
        name=[
            "arm_joint1",
            "arm_joint2",
            "arm_joint3",
            "arm_joint5",
            "arm_joint6",
            "gripper",
        ],
        position=[0.1, -0.2, 0.3, -0.4, 0.5, 1.0],
    )
    assert module._measured_action_from_joint_state(message, gripper_command=None) is None
    action = module._measured_action_from_joint_state(message, gripper_command=1.0)
    assert action is not None
    assert action[-1] == 1.0
    assert action[:5].tolist() == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5])
