"""ROS-independent decoding and exact timestamp joining for hover data."""

from __future__ import annotations

from typing import Any

import numpy as np

from .schema import (
    ARM_JOINT_NAMES,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_KEYS,
    IMAGE_WIDTH,
    gripper_normalized_to_angle,
    validate_action,
    validate_state,
)

HEAD_CAMERA_TOPIC = "/head_camera/color/image_raw"
HAND_CAMERA_TOPIC = "/hand_camera/color/image_raw"
# The bridge-side velocity publisher should use a stamped Twist (or Odometry)
# message on this topic.  Keeping the topic local to hover IL avoids changing
# the existing pose message type and preserves exact-time state joining.
DRONE_VELOCITY_TOPIC = "/drone/velocity"


def message_timestamp_ns(message: Any) -> int | None:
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


def parse_named_positions(message: Any) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, position in zip(message.name, message.position):
        value = float(position)
        if not np.isfinite(value):
            raise ValueError(f"non-finite position for {name}")
        values[str(name)] = value
    return values


def parse_platform_velocity(message: Any) -> tuple[np.ndarray, np.ndarray]:
    """Decode world linear and body angular platform velocity from ROS data.

    The accepted message layouts are ``TwistStamped`` (``message.twist``) and
    ``Odometry`` (``message.twist.twist``).  The producer must publish linear
    velocity in the world frame and angular velocity in the flight-body frame,
    matching the simulator flight-controller state contract.
    """

    value = message
    twist = getattr(value, "twist", None)
    if twist is not None:
        value = twist
        nested = getattr(value, "twist", None)
        if nested is not None:
            value = nested
    linear = getattr(value, "linear", None)
    angular = getattr(value, "angular", None)
    if linear is None or angular is None:
        raise RuntimeError("platform velocity message must contain linear and angular vectors")
    try:
        linear_array = np.asarray(
            [float(linear.x), float(linear.y), float(linear.z)], dtype=np.float32
        )
        angular_array = np.asarray(
            [float(angular.x), float(angular.y), float(angular.z)], dtype=np.float32
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise RuntimeError("platform velocity vectors are malformed") from error
    if not np.isfinite(linear_array).all() or not np.isfinite(angular_array).all():
        raise RuntimeError("platform velocity must contain only finite values")
    return linear_array, angular_array


def image_message_to_array(message: Any) -> np.ndarray:
    height = int(message.height)
    width = int(message.width)
    encoding = str(getattr(message, "encoding", "rgb8") or "rgb8").lower()
    if (height, width) != (IMAGE_HEIGHT, IMAGE_WIDTH) or encoding != "rgb8":
        raise RuntimeError(
            f"expected rgb8 image {(IMAGE_HEIGHT, IMAGE_WIDTH)}, got "
            f"{encoding} {(height, width)}"
        )
    row_bytes = width * IMAGE_CHANNELS
    step = int(getattr(message, "step", row_bytes) or row_bytes)
    if step != row_bytes:
        raise RuntimeError(f"expected tightly packed RGB rows, got step={step}")
    data = np.frombuffer(message.data, dtype=np.uint8)
    if data.size != height * row_bytes:
        raise RuntimeError(f"unexpected RGB payload size: {data.size}")
    return np.ascontiguousarray(data.reshape((height, width, IMAGE_CHANNELS)))


def _quat_to_matrix(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = quaternion
    norm = math_sqrt(x * x + y * y + z * z + w * w)
    if norm < 1.0e-8 or not np.isfinite(norm):
        raise ValueError("pose quaternion must be non-zero and finite")
    x, y, z, w = (value / norm for value in quaternion)
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def math_sqrt(value: float) -> float:
    return float(np.sqrt(value))


def geometric_attitude_error(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    """Return ``0.5 vee(R_ref.T R - R.T R_ref)`` for identity reference."""

    rotation = _quat_to_matrix(quaternion)
    skew = 0.5 * (rotation - rotation.T)
    return np.asarray((skew[2, 1], skew[0, 2], skew[1, 0]), dtype=np.float32)


def build_state(
    pose_message: Any,
    joint_state_message: Any,
    *,
    hover_position: tuple[float, float, float],
    velocity_message: Any,
) -> np.ndarray:
    """Build the v2 18-D state at one exact simulation timestamp."""

    pose = pose_message.pose
    position_error = np.asarray(
        [
            float(hover_position[0]) - float(pose.position.x),
            float(hover_position[1]) - float(pose.position.y),
            float(hover_position[2]) - float(pose.position.z),
        ],
        dtype=np.float32,
    )
    attitude_error = geometric_attitude_error(
        (
            float(pose.orientation.x),
            float(pose.orientation.y),
            float(pose.orientation.z),
            float(pose.orientation.w),
        )
    )
    linear_velocity_world, angular_velocity_body = parse_platform_velocity(velocity_message)
    positions = parse_named_positions(joint_state_message)
    missing = [*ARM_JOINT_NAMES, "gripper"]
    missing = [name for name in missing if name not in positions]
    if missing:
        raise RuntimeError(f"joint state is missing {missing}")
    state = np.concatenate(
        (
            position_error,
            attitude_error,
            linear_velocity_world,
            angular_velocity_body,
            np.asarray([positions[name] for name in ARM_JOINT_NAMES], dtype=np.float32),
            np.asarray([gripper_normalized_to_angle(positions["gripper"])], dtype=np.float32),
        )
    )
    return state


def build_action(
    state: Any,
    *,
    gripper_command: float,
) -> np.ndarray:
    """Build the same-frame measured-joint label and binary gripper command."""

    state_array = validate_state(state)

    gripper = float(gripper_command)
    if not np.isfinite(gripper) or gripper not in (-1.0, 1.0):
        raise RuntimeError(f"gripper command must be exactly -1 or +1, got {gripper!r}")

    return validate_action(
        np.asarray(
            [*state_array[12:17], gripper],
            dtype=np.float32,
        )
    )


class TimestampFrameJoiner:
    """Join v2 platform pose/velocity, measured joints, and both images."""

    def __init__(self, *, max_pending: int = 128) -> None:
        self.max_pending = int(max_pending)
        if self.max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self._streams: dict[str, dict[int, Any]] = {
            "pose": {},
            "joint_state": {},
            "drone_velocity": {},
            HEAD_IMAGE_KEY: {},
            HAND_IMAGE_KEY: {},
        }
        self.last_emitted_timestamp_ns: int | None = None

    def add(self, stream: str, message: Any, value: Any = None) -> bool:
        if stream not in self._streams:
            raise KeyError(f"unknown stream {stream}")
        timestamp_ns = message_timestamp_ns(message)
        if timestamp_ns is None:
            return False
        self._streams[stream][timestamp_ns] = message if value is None else value
        self._trim()
        return True

    def _trim(self) -> None:
        timestamps: set[int] = set()
        for stream in self._streams.values():
            timestamps.update(stream)
        if len(timestamps) <= self.max_pending:
            return
        keep_from = sorted(timestamps)[-self.max_pending]
        for stream in self._streams.values():
            for timestamp_ns in list(stream):
                if timestamp_ns < keep_from:
                    stream.pop(timestamp_ns, None)

    def peek_ready(self) -> tuple[int, dict[str, Any]] | None:
        common: set[int] | None = None
        for stream in self._streams.values():
            common = set(stream) if common is None else common.intersection(stream)
        if not common:
            return None
        for timestamp_ns in sorted(common):
            if (
                self.last_emitted_timestamp_ns is not None
                and timestamp_ns <= self.last_emitted_timestamp_ns
            ):
                self.mark_emitted(timestamp_ns)
                continue
            return timestamp_ns, {name: stream[timestamp_ns] for name, stream in self._streams.items()}
        return None

    def mark_emitted(self, timestamp_ns: int) -> None:
        for stream in self._streams.values():
            stream.pop(int(timestamp_ns), None)
        self.last_emitted_timestamp_ns = int(timestamp_ns)


class LatestHoverFrameJoiner:
    """Join the newest complete hover observation by simulation timestamp.

    Exact common timestamps are preferred because collection uses the same
    contract.  A small, explicit age bound can be supplied for a camera frame
    that was dropped by BEST_EFFORT delivery; such a pair is marked as
    degraded so deployment can report the condition instead of silently
    changing the observation contract.
    """

    def __init__(
        self,
        *,
        image_keys: tuple[str, ...] = IMAGE_KEYS,
        max_image_age_ns: int = 0,
        max_pending: int = 128,
    ) -> None:
        if not image_keys:
            raise ValueError("at least one image stream is required")
        if max_image_age_ns < 0 or max_pending <= 0:
            raise ValueError("max_image_age_ns and max_pending must be non-negative/positive")
        self.image_keys = tuple(image_keys)
        self.max_image_age_ns = int(max_image_age_ns)
        self.max_pending = int(max_pending)
        self.poses: dict[int, Any] = {}
        self.joints: dict[int, Any] = {}
        self.velocities: dict[int, Any] = {}
        self.images: dict[str, dict[int, np.ndarray]] = {
            key: {} for key in self.image_keys
        }
        self.last_emitted_timestamp_ns: int | None = None
        self.last_image_age_ns = 0
        self.last_used_fallback = False

    def add_pose(self, message: Any) -> bool:
        timestamp_ns = message_timestamp_ns(message)
        if timestamp_ns is None:
            return False
        self.poses[timestamp_ns] = message
        self._trim()
        return True

    def add_joint(self, message: Any) -> bool:
        timestamp_ns = message_timestamp_ns(message)
        if timestamp_ns is None:
            return False
        self.joints[timestamp_ns] = message
        self._trim()
        return True

    def add_velocity(self, message: Any) -> bool:
        timestamp_ns = message_timestamp_ns(message)
        if timestamp_ns is None:
            return False
        self.velocities[timestamp_ns] = message
        self._trim()
        return True

    def add_image(self, image_key: str, message: Any, image: np.ndarray) -> bool:
        if image_key not in self.image_keys:
            raise KeyError(f"unknown image stream: {image_key}")
        timestamp_ns = message_timestamp_ns(message)
        if timestamp_ns is None:
            return False
        self.images[image_key][timestamp_ns] = image
        self._trim()
        return True

    def _trim(self) -> None:
        if (
            len(self.poses) <= self.max_pending
            and len(self.joints) <= self.max_pending
            and len(self.velocities) <= self.max_pending
            and all(
                len(stream) <= self.max_pending for stream in self.images.values()
            )
        ):
            return
        # Keep the newest ``max_pending`` entries in each state stream.  The
        # explicit sorted slice avoids depending on insertion order.
        for stream in (self.poses, self.joints, self.velocities):
            if len(stream) > self.max_pending:
                for timestamp_ns in sorted(stream)[:-self.max_pending]:
                    stream.pop(timestamp_ns, None)
        for stream in self.images.values():
            if len(stream) > self.max_pending:
                for timestamp_ns in sorted(stream)[:-self.max_pending]:
                    stream.pop(timestamp_ns, None)

    def pop_latest_ready(
        self,
    ) -> tuple[int, Any, Any, Any, dict[str, np.ndarray]] | None:
        state_common = set(self.poses).intersection(self.joints).intersection(self.velocities)
        if self.last_emitted_timestamp_ns is not None:
            state_common = {
                timestamp_ns
                for timestamp_ns in state_common
                if timestamp_ns > self.last_emitted_timestamp_ns
            }
        if not state_common:
            return None

        exact_common = set(state_common)
        for stream in self.images.values():
            exact_common.intersection_update(stream)
        used_fallback = False
        if exact_common:
            timestamp_ns = max(exact_common)
        else:
            if self.max_image_age_ns <= 0:
                return None
            # A previous image is a fallback only after every camera stream has
            # advanced beyond the candidate state stamp.  Before that point the
            # exact image may simply be waiting in the ROS callback queue.
            fallback_candidates = []
            for candidate in state_common:
                if all(
                    stream
                    and max(stream) > candidate
                    and any(
                        stamp <= candidate
                        and candidate - stamp <= self.max_image_age_ns
                        for stamp in stream
                    )
                    for stream in self.images.values()
                ):
                    fallback_candidates.append(candidate)
            if not fallback_candidates:
                return None
            timestamp_ns = max(fallback_candidates)
            used_fallback = True

        pose = self.poses[timestamp_ns]
        joints = self.joints[timestamp_ns]
        velocity = self.velocities[timestamp_ns]
        image_timestamps: dict[str, int] = {}
        images: dict[str, np.ndarray] = {}
        for key in self.image_keys:
            stream = self.images[key]
            exact = stream.get(timestamp_ns)
            if exact is not None:
                image_timestamps[key] = timestamp_ns
                images[key] = exact
                continue
            if self.max_image_age_ns <= 0:
                return None
            candidates = [stamp for stamp in stream if stamp <= timestamp_ns]
            if not candidates:
                return None
            image_timestamp_ns = max(candidates)
            age_ns = timestamp_ns - image_timestamp_ns
            if age_ns > self.max_image_age_ns:
                return None
            image_timestamps[key] = image_timestamp_ns
            images[key] = stream[image_timestamp_ns]
        self.last_image_age_ns = max(
            timestamp_ns - image_timestamps[key] for key in self.image_keys
        )
        self.last_used_fallback = used_fallback
        # State messages older than the emitted one cannot become useful again.
        for stream in (self.poses, self.joints, self.velocities):
            for old_timestamp_ns in list(stream):
                if old_timestamp_ns <= timestamp_ns:
                    stream.pop(old_timestamp_ns, None)
        for stream in self.images.values():
            for old_timestamp_ns in list(stream):
                if old_timestamp_ns <= timestamp_ns:
                    stream.pop(old_timestamp_ns, None)
        self.last_emitted_timestamp_ns = timestamp_ns
        return timestamp_ns, pose, joints, velocity, images


__all__ = [
    "HAND_CAMERA_TOPIC",
    "HEAD_CAMERA_TOPIC",
    "DRONE_VELOCITY_TOPIC",
    "LatestHoverFrameJoiner",
    "TimestampFrameJoiner",
    "build_action",
    "build_state",
    "image_message_to_array",
    "message_timestamp_ns",
    "parse_platform_velocity",
]
