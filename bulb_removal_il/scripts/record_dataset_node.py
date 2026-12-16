#!/usr/bin/env python3
"""Record measured fixed-remove-once episodes from ROS 2 into LeRobot.

This backend is used exclusively by ``record_fixed_dataset.py``.  It joins
measured joint state, the known/current gripper command, and both RGB streams
by their exact simulation timestamp.  The fixed scene starts with the gripper
open, so startup frames are labeled with the known ``+1`` command.  Task truth
is used only transiently for the success gate and is never written to the
dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_cache = ROOT / "cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(_cache))
os.environ.setdefault("HF_DATASETS_CACHE", str(_cache / "datasets"))
os.environ.setdefault("HF_HUB_CACHE", str(_cache / "hub"))

from bulb_removal_il.dataset.writer import DatasetWriterClient
from bulb_removal_il.ros_observation import (
    HAND_CAMERA_TOPIC,
    HEAD_CAMERA_TOPIC,
    TimestampFrameJoiner,
    image_message_to_array,
    message_timestamp_ns,
    parse_joint_positions,
    state_from_joint_state,
)
from bulb_removal_il.schema import (
    ACTION_NAMES,
    ARM_JOINT_LIMITS_RAD,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_KEYS,
    SUCCESS_ROTATION_RAD,
    TASK_DESCRIPTION,
    validate_action,
)
COMPLETION_MARKER_SCHEMA = "rflyarm_il_fixed_remove_once_completion_v1"
COMPLETION_DRAIN_S = 0.75
# The scene-authored initial gripper target is fully open.  Treat that known
# target as the initial binary command so startup frames can be recorded before
# the first explicit ROS gripper command (which is sent only after grasp).
INITIAL_GRIPPER_COMMAND = 1.0

# Backward-compatible private aliases retained for existing tests and callers.
_message_timestamp_ns = message_timestamp_ns
_parse_joint_positions = parse_joint_positions
_state_from_joint_state = state_from_joint_state


@dataclass(slots=True)
class FrameSample:
    state: np.ndarray
    action: np.ndarray
    images: dict[str, np.ndarray]
    timestamp_ns: int


@dataclass(frozen=True, slots=True)
class CompletionResult:
    status: str
    final_rotation_rad: float | None
    simulation_time_ns: int | None
    error: str | None


def _read_completion_marker(path: Path) -> CompletionResult | None:
    """Read an atomic fixed-stroke marker; ``running`` means not complete."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        raise RuntimeError(f"completion marker is not an object: {path}")
    if payload.get("schema") != COMPLETION_MARKER_SCHEMA:
        raise RuntimeError(f"unexpected completion marker schema: {payload.get('schema')!r}")
    status = str(payload.get("status", ""))
    if status == "running":
        return None
    if status not in {"success", "failure"}:
        raise RuntimeError(f"unexpected completion marker status: {status!r}")
    rotation = payload.get("final_rotation_rad")
    final_rotation_rad = None if rotation is None else float(rotation)
    if final_rotation_rad is not None and not np.isfinite(final_rotation_rad):
        raise RuntimeError("completion marker rotation is not finite")
    timestamp = payload.get("simulation_time_ns")
    simulation_time_ns = None if timestamp is None else int(timestamp)
    return CompletionResult(
        status=status,
        final_rotation_rad=final_rotation_rad,
        simulation_time_ns=simulation_time_ns,
        error=None if payload.get("error") is None else str(payload.get("error")),
    )


def _completion_tail_is_drained(
    result: CompletionResult,
    *,
    last_sample_ns: int | None,
    completion_seen_at: float,
    last_frame_at: float,
    now: float,
) -> bool:
    """Wait for the final synchronized frame or a short quiet drain period."""

    if (
        result.simulation_time_ns is not None
        and last_sample_ns is not None
        and last_sample_ns >= result.simulation_time_ns
    ):
        return True
    return now - max(completion_seen_at, last_frame_at) >= COMPLETION_DRAIN_S


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record measured fixed-remove-once episodes into LeRobot."
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--socket", type=Path, default=ROOT / "cache" / "lerobot_writer.sock")
    parser.add_argument("--min-rotation-rad", type=float, default=SUCCESS_ROTATION_RAD)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--completion-marker", type=Path, required=True)
    return parser


def _action_from_joint_state(
    message,
    *,
    gripper_command: float | None = None,
    clip_arm: bool = True,
) -> np.ndarray:
    positions = parse_joint_positions(message)
    action_values: list[float] = []
    for joint_name, (lower, upper) in zip(ACTION_NAMES[:-1], ARM_JOINT_LIMITS_RAD, strict=True):
        value = float(positions[joint_name])
        if clip_arm:
            value = float(np.clip(value, lower, upper))
        action_values.append(value)
    if gripper_command is None:
        gripper = positions.get("gripper")
        if gripper is None:
            raise RuntimeError("joint_states does not contain gripper feedback")
        gripper_command = 1.0 if float(gripper) >= 0.0 else -1.0
    action_values.append(1.0 if float(gripper_command) >= 0.0 else -1.0)
    return validate_action(action_values)


def _measured_action_from_joint_state(
    message,
    *,
    gripper_command: float | None,
) -> np.ndarray | None:
    """Build a measured-state action only when a command label is known.

    The ROS command message has no timestamp.  ``None`` therefore means the
    frame must be discarded rather than labeled retroactively from a later
    open/close command.
    """

    if gripper_command is None:
        return None
    return _action_from_joint_state(
        message,
        gripper_command=gripper_command,
        clip_arm=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("episodes must be positive")

    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Float64
    from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, TOPICS

    import rclpy

    class Recorder(Node):
        def __init__(self) -> None:
            super().__init__("rflyarm_il_ros2_recorder")
            camera_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=DEFAULT_PUBLISH_CONFIG.camera_queue_depth,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.last_gripper_command: float | None = INITIAL_GRIPPER_COMMAND
            self._joiner = TimestampFrameJoiner()
            # Pair state and images by source timestamp after taking from DDS.
            self.create_subscription(
                JointState,
                TOPICS.joint_states,
                self._joint_cb,
                DEFAULT_PUBLISH_CONFIG.synchronized_state_queue_depth,
            )
            # Both independent and combined targets supply gripper labels.
            self.create_subscription(
                Float64,
                TOPICS.gripper_command,
                self._gripper_command_cb,
                DEFAULT_PUBLISH_CONFIG.command_queue_depth,
            )
            self.create_subscription(
                JointState,
                TOPICS.joint_command,
                self._joint_command_cb,
                DEFAULT_PUBLISH_CONFIG.command_queue_depth,
            )
            self.create_subscription(Image, HEAD_CAMERA_TOPIC, self._head_cb, camera_qos)
            self.create_subscription(Image, HAND_CAMERA_TOPIC, self._hand_cb, camera_qos)

        def _joint_cb(self, message: JointState) -> None:
            # Capture the command known when this measured state arrived; a
            # later command callback must not relabel an earlier frame.
            self._joiner.add_joint(
                message,
                gripper_command=self.last_gripper_command,
            )

        def _set_gripper(self, value: float) -> None:
            if not np.isfinite(value) or abs(value) > 1.0:
                raise ValueError("gripper command must be finite and normalized")
            self.last_gripper_command = 1.0 if value >= 0.0 else -1.0

        def _gripper_command_cb(self, message: Float64) -> None:
            self._set_gripper(message.data)

        def _joint_command_cb(self, message: JointState) -> None:
            positions = parse_joint_positions(message)
            gripper = positions.get("gripper")
            if gripper is not None:
                self._set_gripper(float(gripper))

        def _head_cb(self, message: Image) -> None:
            image = image_message_to_array(message)
            self._joiner.add_image(HEAD_IMAGE_KEY, message, image)

        def _hand_cb(self, message: Image) -> None:
            image = image_message_to_array(message)
            self._joiner.add_image(HAND_IMAGE_KEY, message, image)

        def _sample(self) -> FrameSample | None:
            joined = self._joiner.peek_ready()
            if joined is None:
                return None
            timestamp_ns, joint_state, images, captured_command = joined
            # Neither gripper command path requires a timestamp. Only use
            # the command known when this joint state arrived.  Never fall
            # back to a later command: doing so would retroactively relabel
            # earlier frames at an open/close boundary.
            action = _measured_action_from_joint_state(
                joint_state,
                gripper_command=captured_command,
            )
            if action is None:
                self._joiner.mark_emitted(timestamp_ns)
                return None
            self._joiner.mark_emitted(timestamp_ns)
            state = state_from_joint_state(joint_state)
            return FrameSample(
                state=state,
                action=action,
                images=images,
                timestamp_ns=timestamp_ns,
            )

    writer = DatasetWriterClient(args.socket)
    rclpy.init(args=None)
    node = Recorder()
    finalized = False
    try:
        start = time.monotonic()
        episodes = 0
        capturing = False
        episode_open = False
        episode_frame_count = 0
        last_sample_ns: int | None = None
        completion_result: CompletionResult | None = None
        completion_seen_at: float | None = None
        last_frame_at = time.monotonic()

        while rclpy.ok() and episodes < args.episodes:
            rclpy.spin_once(node, timeout_sec=0.02)
            sample = node._sample()
            if sample is not None:
                if sample.timestamp_ns != last_sample_ns and (
                    last_sample_ns is None or sample.timestamp_ns > last_sample_ns
                ):
                    last_sample_ns = sample.timestamp_ns
                    last_frame_at = time.monotonic()
                    if not capturing:
                        capturing = True
                        episode_open = True
                        writer.begin_episode()
                        print(f"[IL] episode {episodes + 1}: capture started", flush=True)
                    writer.add_frame(
                        state=sample.state,
                        action=sample.action,
                        images=sample.images,
                        task=TASK_DESCRIPTION,
                    )
                    episode_frame_count += 1

            if completion_result is None:
                completion_result = _read_completion_marker(args.completion_marker)
                if completion_result is not None:
                    completion_seen_at = time.monotonic()
                    if completion_result.status == "failure":
                        raise RuntimeError(
                            "fixed demonstration failed: "
                            f"{completion_result.error or 'unknown error'}"
                        )

            now = time.monotonic()
            if (
                completion_result is not None
                and completion_result.status == "success"
                and completion_seen_at is not None
                and _completion_tail_is_drained(
                    completion_result,
                    last_sample_ns=last_sample_ns,
                    completion_seen_at=completion_seen_at,
                    last_frame_at=last_frame_at,
                    now=now,
                )
            ):
                rotation_rad = float(completion_result.final_rotation_rad or 0.0)
                if rotation_rad <= args.min_rotation_rad:
                    raise RuntimeError(
                        "completed fixed rotation did not exceed threshold: "
                        f"{rotation_rad:.4f} <= {args.min_rotation_rad:.4f} rad"
                    )
                if not episode_open or episode_frame_count <= 0:
                    raise RuntimeError("fixed demonstration completed without recorded frames")
                # The finalized LeRobot dataset stores its own episode count
                # and frame metadata in meta/info.json and meta/episodes.
                writer.commit_episode()
                episodes += 1
                print(
                    f"[IL] episode {episodes}: committed after completion "
                    f"rotation={rotation_rad:.4f} rad frames={episode_frame_count}",
                    flush=True,
                )
                capturing = False
                episode_open = False
                episode_frame_count = 0
                continue
            if time.monotonic() - start > args.timeout_s:
                raise TimeoutError("timed out waiting for fixed demonstration completion")
        writer.finalize()
        finalized = True
        return 0
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            if episode_open:
                writer.abort_episode()
            if not finalized:
                try:
                    writer.finalize()
                finally:
                    finalized = True
        finally:
            try:
                writer.close()
            except Exception:
                pass
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
