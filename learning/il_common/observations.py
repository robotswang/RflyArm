"""Exact multi-stream collection and lossless RGB8 decoding, without ROS imports."""

from __future__ import annotations

from typing import Any

import numpy as np

from .contract import IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH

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
        raise RuntimeError(f"unexpected image payload size: {data.size}; expected {expected_values}")
    return np.ascontiguousarray(data.reshape((height, width, int(image_channels))))


class ExactFrameJoiner:
    """Bound pending simulation stamps globally, emitting complete frames in order."""

    def __init__(self, streams: tuple[str, ...], *, max_pending: int = 128) -> None:
        if not streams or len(set(streams)) != len(streams):
            raise ValueError("streams must be non-empty and distinct")
        self.max_pending = int(max_pending)
        if self.max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self._streams: dict[str, dict[int, Any]] = {name: {} for name in streams}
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
        streams = iter(self._streams.values())
        common = set(next(streams))
        for stream in streams:
            common.intersection_update(stream)
        for timestamp_ns in sorted(common):
            previous = self.last_emitted_timestamp_ns
            if previous is not None and timestamp_ns <= previous:
                self._discard(timestamp_ns)
                continue
            return timestamp_ns, {name: stream[timestamp_ns] for name, stream in self._streams.items()}
        return None

    def _discard(self, timestamp_ns: int) -> None:
        for stream in self._streams.values():
            stream.pop(timestamp_ns, None)

    def mark_emitted(self, timestamp_ns: int) -> None:
        stamp = int(timestamp_ns)
        self._discard(stamp)
        # Late duplicates can never move the playback cursor backwards.
        if self.last_emitted_timestamp_ns is None or stamp > self.last_emitted_timestamp_ns:
            self.last_emitted_timestamp_ns = stamp

    def missing_streams(self, timestamp_ns: int) -> tuple[str, ...]:
        """Return synchronized streams that have not received ``timestamp_ns``.

        This is intentionally diagnostic-only; collection still fails closed
        on a missing source stamp instead of interpolating or silently
        discarding it.
        """

        timestamp_ns = int(timestamp_ns)
        return tuple(name for name, stream in self._streams.items() if timestamp_ns not in stream)

    def pending_timestamp_bounds(self) -> dict[str, tuple[int | None, int | None]]:
        """Return the oldest/newest pending stamp for each synchronized stream.

        This is deliberately a cheap, read-only diagnostic.  It is useful when
        strict collection rejects a gap: the bounds distinguish a stream that
        never delivered the expected stamp from one whose callback is merely
        queued behind newer messages.  The joiner contract itself remains
        exact-timestamp only; this method never changes pending data.
        """

        return {
            name: (
                min(stream) if stream else None,
                max(stream) if stream else None,
            )
            for name, stream in self._streams.items()
        }
