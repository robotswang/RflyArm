"""Tests for the collection/deployment ROS observation contract."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from bulb_removal_il.ros_observation import (
    LatestFrameJoiner,
    TimestampFrameJoiner,
    image_message_to_array,
    message_timestamp_ns,
    state_from_joint_state,
)


def _header(stamp_ns: int) -> SimpleNamespace:
    return SimpleNamespace(
        stamp=SimpleNamespace(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)
    )


def test_state_from_joint_state_matches_training_units() -> None:
    message = SimpleNamespace(
        name=["arm_joint1", "arm_joint2", "arm_joint3", "arm_joint5", "arm_joint6", "gripper"],
        position=[0.1, -0.2, 0.3, -0.4, 0.5, 1.0],
    )

    state = state_from_joint_state(message)

    assert state.dtype == np.float32
    assert state.tolist() == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5, math.pi / 6.0])


def test_image_message_requires_tightly_packed_rgb8() -> None:
    values = np.arange(2 * 3 * 3, dtype=np.uint8)
    message = SimpleNamespace(height=2, width=3, encoding="rgb8", step=9, data=values.tobytes())

    image = image_message_to_array(message, image_height=2, image_width=3)

    assert image.shape == (2, 3, 3)
    assert image.dtype == np.uint8
    assert image.flags.c_contiguous
    assert np.array_equal(image.reshape(-1), values)


def test_image_message_rejects_bgr_or_padding() -> None:
    data = bytes(2 * 3 * 3)
    with pytest.raises(RuntimeError, match="encoding"):
        image_message_to_array(
            SimpleNamespace(height=2, width=3, encoding="bgr8", step=9, data=data),
            image_height=2,
            image_width=3,
        )
    with pytest.raises(RuntimeError, match="stride"):
        image_message_to_array(
            SimpleNamespace(height=2, width=3, encoding="rgb8", step=12, data=bytes(24)),
            image_height=2,
            image_width=3,
        )


def test_timestamp_joiner_accepts_generic_metadata() -> None:
    joiner = TimestampFrameJoiner(image_keys=("head", "hand"))
    joint = SimpleNamespace(header=_header(123))
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    joiner.add_joint(joint, metadata={"source": "deploy"})
    joiner.add_image("head", SimpleNamespace(header=_header(123)), image)
    joiner.add_image("hand", SimpleNamespace(header=_header(123)), image)

    ready = joiner.pop_ready()

    assert ready is not None
    assert ready[0] == 123
    assert ready[3] == {"source": "deploy"}
    assert message_timestamp_ns(joint) == 123


def test_timestamp_joiner_can_drop_backlog_and_return_latest() -> None:
    joiner = TimestampFrameJoiner(image_keys=("head", "hand"))
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    for stamp in (100, 120):
        joiner.add_joint(SimpleNamespace(header=_header(stamp)))
        joiner.add_image("head", SimpleNamespace(header=_header(stamp)), image)
        joiner.add_image("hand", SimpleNamespace(header=_header(stamp)), image)

    latest = joiner.pop_latest_ready()

    assert latest is not None
    assert latest[0] == 120
    assert joiner.pop_ready() is None


def test_latest_frame_joiner_accepts_recent_asynchronous_cameras() -> None:
    joiner = LatestFrameJoiner(image_keys=("head", "hand"), max_image_age_ns=60)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    joiner.add_image("head", SimpleNamespace(header=_header(80)), image)
    joiner.add_image("hand", SimpleNamespace(header=_header(60)), image)
    joint = SimpleNamespace(header=_header(100))
    joiner.add_joint(joint)

    ready = joiner.pop_latest_ready()

    assert ready is not None
    assert ready[0] == 100
    assert ready[1] is joint
    assert ready[3] == {"head": 80, "hand": 60}
    assert joiner.pop_latest_ready() is None


def test_latest_frame_joiner_rejects_future_or_stale_camera() -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    joiner = LatestFrameJoiner(image_keys=("head", "hand"), max_image_age_ns=60)
    joiner.add_joint(SimpleNamespace(header=_header(100)))
    joiner.add_image("head", SimpleNamespace(header=_header(101)), image)
    joiner.add_image("hand", SimpleNamespace(header=_header(80)), image)
    assert joiner.pop_latest_ready() is None

    joiner.add_image("head", SimpleNamespace(header=_header(80)), image)
    joiner.add_image("hand", SimpleNamespace(header=_header(39)), image)
    assert joiner.pop_latest_ready() is None
