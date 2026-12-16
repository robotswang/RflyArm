"""ROS-independent helpers for the RflyArm LeRobot observation contract.

The ROS 2 recorder and deployment client run under the system Python used by
ROS Humble, while the ACT model runs in the separate ``lerobot`` Conda
environment.  Keeping timestamp joining, image decoding, and state conversion
in this dependency-light module guarantees that collection and deployment
construct identical observations without importing ``rclpy`` here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from learning.il_common.observations import (
    ExactFrameJoiner,
    HAND_CAMERA_TOPIC,
    HEAD_CAMERA_TOPIC,
    image_message_to_array,
    message_timestamp_ns,
)

from .schema import (
    ACTION_NAMES,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_KEYS,
    gripper_normalized_to_angle,
    validate_state,
)


def parse_joint_positions(message: Any) -> dict[str, float]:
    """Return all finite named positions from a JointState-like message."""

    positions: dict[str, float] = {}
    for name, position in zip(message.name, message.position):
        value = float(position)
        if np.isfinite(value):
            positions[str(name)] = value
    return positions


def state_from_joint_state(message: Any) -> np.ndarray:
    """Build the exact six-dimensional state used during ACT training."""

    positions = parse_joint_positions(message)
    missing = [name for name in ACTION_NAMES[:-1] if name not in positions]
    if missing:
        raise RuntimeError(f"joint_states is missing arm feedback: {missing}")
    gripper_normalized = positions.get("gripper")
    if gripper_normalized is None:
        raise RuntimeError("joint_states does not contain gripper feedback")
    state_values = [positions[name] for name in ACTION_NAMES[:-1]]
    state_values.append(gripper_normalized_to_angle(gripper_normalized))
    return validate_state(state_values)


class TimestampFrameJoiner:
    """Preserve the fixed dataset's joint/metadata and image tuple format."""

    def __init__(self, image_keys: tuple[str, ...] = IMAGE_KEYS, max_pending: int = 128) -> None:
        if not image_keys:
            raise ValueError("at least one image stream is required")
        self.image_keys = tuple(image_keys)
        self._joiner = ExactFrameJoiner(("joint_state", *image_keys), max_pending=max_pending)
        self.max_pending = self._joiner.max_pending
        self.joints = self._joiner._streams["joint_state"]
        self.images = {key: self._joiner._streams[key] for key in self.image_keys}

    @property
    def last_emitted_timestamp_ns(self) -> int | None:
        return self._joiner.last_emitted_timestamp_ns

    def add_joint(self, message: Any, *, metadata: Any = None, gripper_command: Any = None) -> bool:
        """Add joint feedback and optional per-sample metadata.

        ``gripper_command`` remains as a compatibility keyword for the existing
        recorder; new callers should use the more general ``metadata`` name.
        """

        if metadata is not None and gripper_command is not None:
            raise ValueError("metadata and gripper_command cannot both be supplied")
        if metadata is None:
            metadata = gripper_command
        return self._joiner.add("joint_state", message, (message, metadata))

    def add_image(self, image_key: str, message: Any, image: np.ndarray) -> bool:
        if image_key not in self.images:
            raise KeyError(f"unknown image stream: {image_key}")
        return self._joiner.add(image_key, message, image)

    def peek_ready(self) -> tuple[int, Any, dict[str, np.ndarray], Any] | None:
        ready = self._joiner.peek_ready()
        if ready is None:
            return None
        stamp, images = ready
        joint_message, metadata = images.pop("joint_state")
        return stamp, joint_message, images, metadata

    def mark_emitted(self, timestamp_ns: int) -> None:
        self._joiner.mark_emitted(timestamp_ns)

    def pop_ready(self) -> tuple[int, Any, dict[str, np.ndarray], Any] | None:
        ready = self.peek_ready()
        if ready is None:
            return None
        self.mark_emitted(ready[0])
        return ready

    def pop_latest_ready(self) -> tuple[int, Any, dict[str, np.ndarray], Any] | None:
        """Pop all complete timestamps and return only the newest observation."""

        latest = None
        while True:
            ready = self.pop_ready()
            if ready is None:
                return latest
            latest = ready


class LatestFrameJoiner:
    """Pair each new joint sample with recent images from asynchronous cameras.

    Isaac Sim advances joint feedback on the physics/state clock, while RTX
    camera frames become ready on independent render updates.  The streams are
    therefore not guaranteed to carry identical timestamps even though they
    describe the same 50 Hz simulation time scale.  Deployment uses the joint
    stamp as its control clock and accepts only bounded-age camera samples.
    """

    def __init__(self, image_keys: tuple[str, ...] = IMAGE_KEYS, max_image_age_ns: int = 60_000_000) -> None:
        if not image_keys:
            raise ValueError("at least one image stream is required")
        if max_image_age_ns < 0:
            raise ValueError("max_image_age_ns must be non-negative")
        self.image_keys = tuple(image_keys)
        self.max_image_age_ns = int(max_image_age_ns)
        self.latest_joint: tuple[int, Any] | None = None
        self.latest_images: dict[str, tuple[int, np.ndarray]] = {}
        self.last_emitted_joint_timestamp_ns: int | None = None

    def add_joint(self, message: Any) -> bool:
        timestamp_ns = message_timestamp_ns(message)
        if timestamp_ns is None:
            return False
        previous = self.latest_joint
        if previous is None or timestamp_ns >= previous[0]:
            self.latest_joint = (timestamp_ns, message)
        return True

    def add_image(self, image_key: str, message: Any, image: np.ndarray) -> bool:
        if image_key not in self.image_keys:
            raise KeyError(f"unknown image stream: {image_key}")
        timestamp_ns = message_timestamp_ns(message)
        if timestamp_ns is None:
            return False
        previous = self.latest_images.get(image_key)
        if previous is None or timestamp_ns >= previous[0]:
            self.latest_images[image_key] = (timestamp_ns, image)
        return True

    def pop_latest_ready(self) -> tuple[int, Any, dict[str, np.ndarray], dict[str, int]] | None:
        joint = self.latest_joint
        if joint is None or any(key not in self.latest_images for key in self.image_keys):
            return None
        timestamp_ns, joint_message = joint
        if (
            self.last_emitted_joint_timestamp_ns is not None
            and timestamp_ns <= self.last_emitted_joint_timestamp_ns
        ):
            return None
        image_timestamps_ns = {
            image_key: self.latest_images[image_key][0] for image_key in self.image_keys
        }
        for image_key, image_timestamp_ns in image_timestamps_ns.items():
            age_ns = timestamp_ns - image_timestamp_ns
            if age_ns < 0 or age_ns > self.max_image_age_ns:
                return None
        images = {
            image_key: self.latest_images[image_key][1] for image_key in self.image_keys
        }
        self.last_emitted_joint_timestamp_ns = timestamp_ns
        return timestamp_ns, joint_message, images, image_timestamps_ns


__all__ = [
    "HAND_CAMERA_TOPIC",
    "HAND_IMAGE_KEY",
    "HEAD_CAMERA_TOPIC",
    "HEAD_IMAGE_KEY",
    "LatestFrameJoiner",
    "TimestampFrameJoiner",
    "image_message_to_array",
    "message_timestamp_ns",
    "parse_joint_positions",
    "state_from_joint_state",
]
