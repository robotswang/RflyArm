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

from .schema import (
    ACTION_NAMES,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_KEYS,
    IMAGE_WIDTH,
    gripper_normalized_to_angle,
    validate_state,
)

HEAD_CAMERA_TOPIC = "/head_camera/color/image_raw"
HAND_CAMERA_TOPIC = "/hand_camera/color/image_raw"


def message_timestamp_ns(message: Any) -> int | None:
    """Return a ROS message header timestamp in nanoseconds, if valid."""

    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    try:
        sec = int(stamp.sec)
        nanosec = int(stamp.nanosec)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    if sec < 0 or nanosec < 0 or nanosec >= 1_000_000_000:
        return None
    return sec * 1_000_000_000 + nanosec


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


def image_message_to_array(
    message: Any,
    *,
    image_height: int = IMAGE_HEIGHT,
    image_width: int = IMAGE_WIDTH,
    image_channels: int = IMAGE_CHANNELS,
) -> np.ndarray:
    """Decode a tightly packed ``rgb8`` ROS Image into HWC uint8 RGB."""

    height = int(message.height)
    width = int(message.width)
    encoding = str(getattr(message, "encoding", "rgb8") or "rgb8").lower()
    if (height, width) != (int(image_height), int(image_width)):
        raise RuntimeError(f"unexpected image size: {(height, width)}")
    if encoding != "rgb8":
        raise RuntimeError(f"unexpected image encoding: {encoding!r}; expected 'rgb8'")
    expected_row_bytes = width * int(image_channels)
    step = int(getattr(message, "step", expected_row_bytes) or expected_row_bytes)
    if step != expected_row_bytes:
        raise RuntimeError(
            f"unexpected image row stride: {step}; expected tightly packed {expected_row_bytes}"
        )
    data = np.frombuffer(message.data, dtype=np.uint8)
    expected_values = height * expected_row_bytes
    if data.size != expected_values:
        raise RuntimeError(
            f"unexpected image payload size: {data.size}; expected {expected_values}"
        )
    return np.ascontiguousarray(data.reshape((height, width, int(image_channels))))


class TimestampFrameJoiner:
    """Join one joint sample and all configured image streams by exact stamp."""

    def __init__(self, image_keys: tuple[str, ...] = IMAGE_KEYS, max_pending: int = 128) -> None:
        if not image_keys:
            raise ValueError("at least one image stream is required")
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self.image_keys = tuple(image_keys)
        self.max_pending = int(max_pending)
        self.joints: dict[int, tuple[Any, Any]] = {}
        self.images: dict[str, dict[int, np.ndarray]] = {
            image_key: {} for image_key in self.image_keys
        }
        self.last_emitted_timestamp_ns: int | None = None

    def add_joint(self, message: Any, *, metadata: Any = None, gripper_command: Any = None) -> bool:
        """Add joint feedback and optional per-sample metadata.

        ``gripper_command`` remains as a compatibility keyword for the existing
        recorder; new callers should use the more general ``metadata`` name.
        """

        if metadata is not None and gripper_command is not None:
            raise ValueError("metadata and gripper_command cannot both be supplied")
        # The recorder deliberately passes ``gripper_command=None`` to mark a
        # frame as unlabelled, so the compatibility keyword must win even when
        # its value is None.  Callers never combine it with metadata.
        if gripper_command is not None or metadata is None:
            metadata = gripper_command
        timestamp_ns = message_timestamp_ns(message)
        if timestamp_ns is None:
            return False
        self.joints[timestamp_ns] = (message, metadata)
        self._trim()
        return True

    def add_image(self, image_key: str, message: Any, image: np.ndarray) -> bool:
        if image_key not in self.images:
            raise KeyError(f"unknown image stream: {image_key}")
        timestamp_ns = message_timestamp_ns(message)
        if timestamp_ns is None:
            return False
        self.images[image_key][timestamp_ns] = image
        self._trim()
        return True

    def _trim(self) -> None:
        timestamps: set[int] = set(self.joints)
        for stream in self.images.values():
            timestamps.update(stream)
        if len(timestamps) <= self.max_pending:
            return
        keep_from = sorted(timestamps)[-self.max_pending]
        for timestamp_ns in list(self.joints):
            if timestamp_ns < keep_from:
                self.joints.pop(timestamp_ns, None)
        for stream in self.images.values():
            for timestamp_ns in list(stream):
                if timestamp_ns < keep_from:
                    stream.pop(timestamp_ns, None)

    def peek_ready(self) -> tuple[int, Any, dict[str, np.ndarray], Any] | None:
        """Return the oldest complete, strictly new timestamp without removing it."""

        if not self.joints:
            return None
        common = set(self.joints)
        for image_key in self.image_keys:
            common.intersection_update(self.images[image_key])
        for timestamp_ns in sorted(common):
            previous = self.last_emitted_timestamp_ns
            if previous is not None and timestamp_ns <= previous:
                self._discard(timestamp_ns)
                continue
            joint_message, metadata = self.joints[timestamp_ns]
            images = {
                image_key: self.images[image_key][timestamp_ns]
                for image_key in self.image_keys
            }
            return timestamp_ns, joint_message, images, metadata
        return None

    def mark_emitted(self, timestamp_ns: int) -> None:
        self._discard(int(timestamp_ns))
        self.last_emitted_timestamp_ns = int(timestamp_ns)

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

    def _discard(self, timestamp_ns: int) -> None:
        self.joints.pop(timestamp_ns, None)
        for stream in self.images.values():
            stream.pop(timestamp_ns, None)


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
