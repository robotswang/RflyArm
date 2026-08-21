#!/usr/bin/env python3
"""Record synchronized measured-joint hover demonstrations for ACT."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bulb_removal_hover_il.dataset.writer import DatasetWriterClient
from bulb_removal_hover_il.ros_observation import (
    DRONE_VELOCITY_TOPIC,
    HAND_CAMERA_TOPIC,
    HEAD_CAMERA_TOPIC,
    TimestampFrameJoiner,
    build_action,
    build_state,
    image_message_to_array,
)
from bulb_removal_hover_il.schema import (
    SUCCESS_ROTATION_RAD,
    TASK_DESCRIPTION,
    validate_state_action_pair,
)

COMPLETION_MARKER_SCHEMA = "rflyarm_il_hover_remove_once_completion_v1"
COMPLETION_DRAIN_S = 0.75


@dataclass(frozen=True, slots=True)
class CompletionResult:
    status: str
    final_rotation_rad: float | None
    simulation_time_ns: int | None
    error: str | None


def _read_completion_marker(path: Path) -> CompletionResult | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid completion marker: {path}") from error
    if not isinstance(payload, dict):
        raise RuntimeError("completion marker must contain a JSON object")
    if payload.get("schema") != COMPLETION_MARKER_SCHEMA:
        raise RuntimeError(f"unexpected completion marker schema: {payload.get('schema')!r}")
    status = str(payload.get("status", ""))
    if status == "running":
        return None
    if status not in {"success", "failure"}:
        raise RuntimeError(f"unexpected completion status: {status!r}")
    rotation = payload.get("final_rotation_rad")
    rotation_rad = None if rotation is None else float(rotation)
    if rotation_rad is not None and not np.isfinite(rotation_rad):
        raise RuntimeError("completion rotation is not finite")
    timestamp = payload.get("simulation_time_ns")
    timestamp_ns = None if timestamp is None else int(timestamp)
    return CompletionResult(
        status=status,
        final_rotation_rad=rotation_rad,
        simulation_time_ns=timestamp_ns,
        error=None if payload.get("error") is None else str(payload.get("error")),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--completion-marker", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--min-rotation-rad", type=float, default=SUCCESS_ROTATION_RAD)
    parser.add_argument(
        "--hover-position",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.06, -0.2, 7.701665),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.episodes != 1:
        parser.error("the hover launcher starts one simulator per episode; --episodes must be 1")
    if args.timeout_s <= 0.0:
        parser.error("timeout-s must be positive")

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, JointState
    from geometry_msgs.msg import PoseStamped
    from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, TOPICS

    class RecorderNode(Node):
        def __init__(self) -> None:
            super().__init__("rflyarm_il_hover_recorder")
            self.joiner = TimestampFrameJoiner()
            self.error: BaseException | None = None
            self.last_gripper_command = 1.0
            state_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=DEFAULT_PUBLISH_CONFIG.synchronized_state_queue_depth,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            )
            command_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=DEFAULT_PUBLISH_CONFIG.command_queue_depth,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            )
            camera_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=DEFAULT_PUBLISH_CONFIG.camera_queue_depth,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.create_subscription(PoseStamped, TOPICS.drone_pose, self._pose, state_qos)
            from geometry_msgs.msg import TwistStamped
            self.create_subscription(TwistStamped, DRONE_VELOCITY_TOPIC, self._velocity, state_qos)
            self.create_subscription(JointState, TOPICS.joint_states, self._joints, state_qos)
            # /joint_command has no timestamp and is therefore tracked as an
            # event stream.  Each joint-state frame captures the command known
            # when that measured state arrived; later commands never relabel it.
            self.create_subscription(JointState, TOPICS.joint_command, self._joint_command, command_qos)
            self.create_subscription(Image, HEAD_CAMERA_TOPIC, self._head, camera_qos)
            self.create_subscription(Image, HAND_CAMERA_TOPIC, self._hand, camera_qos)

        def _safe(self, callback, *values) -> None:
            try:
                callback(*values)
            except BaseException as error:
                self.error = error

        def _pose(self, message: PoseStamped) -> None:
            self._safe(self.joiner.add, "pose", message)

        def _joints(self, message: JointState) -> None:
            self._safe(
                self.joiner.add,
                "joint_state",
                message,
                {
                    "message": message,
                    "gripper_command": self.last_gripper_command,
                },
            )

        def _velocity(self, message) -> None:
            self._safe(self.joiner.add, "drone_velocity", message)

        def _joint_command(self, message: JointState) -> None:
            try:
                if len(message.name) != len(message.position):
                    raise ValueError(
                        "joint command name and position arrays must have equal length"
                    )
                for name, value in zip(message.name, message.position):
                    if str(name) != "gripper":
                        continue
                    numeric = float(value)
                    if not np.isfinite(numeric) or abs(numeric) < 1.0e-5:
                        raise ValueError("gripper command must be finite and non-zero")
                    self.last_gripper_command = 1.0 if numeric > 0.0 else -1.0
            except BaseException as error:
                self.error = error

        def _head(self, message: Image) -> None:
            self._safe(self.joiner.add, "observation.images.head", message, image_message_to_array(message))

        def _hand(self, message: Image) -> None:
            self._safe(self.joiner.add, "observation.images.hand", message, image_message_to_array(message))

    writer = DatasetWriterClient(args.socket)
    writer.ping()
    rclpy.init(args=None)
    node = RecorderNode()
    writer_finalized = False
    episode_open = False
    frames = 0
    last_sample_ns: int | None = None
    completion: CompletionResult | None = None
    completion_seen_at: float | None = None
    started_at = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if node.error is not None:
                raise RuntimeError("hover recorder callback failed") from node.error
            ready = node.joiner.peek_ready()
            if ready is not None:
                timestamp_ns, sample = ready
                node.joiner.mark_emitted(timestamp_ns)
                if last_sample_ns is not None and timestamp_ns <= last_sample_ns:
                    raise RuntimeError("frame timestamps are not strictly increasing")
                last_sample_ns = timestamp_ns
                joint_sample = sample["joint_state"]
                joint_state = joint_sample["message"]
                state = build_state(
                    sample["pose"],
                    joint_state,
                    hover_position=tuple(float(value) for value in args.hover_position),
                    velocity_message=sample["drone_velocity"],
                )
                action = build_action(
                    state,
                    gripper_command=joint_sample["gripper_command"],
                )
                state, action = validate_state_action_pair(state, action)
                images = {
                    "observation.images.head": sample["observation.images.head"],
                    "observation.images.hand": sample["observation.images.hand"],
                }
                if not episode_open:
                    writer.begin_episode()
                    episode_open = True
                    frames = 0
                    print("[IL] hover episode capture started", flush=True)
                writer.add_frame(state=state, action=action, images=images, task=TASK_DESCRIPTION)
                frames += 1

            if completion is None:
                completion = _read_completion_marker(args.completion_marker)
                if completion is not None:
                    completion_seen_at = time.monotonic()
                    if completion.status == "failure":
                        raise RuntimeError(
                            f"hover demonstration failed: {completion.error or 'unknown error'}"
                        )

            if completion is not None and completion.status == "success":
                rotation = float(completion.final_rotation_rad or 0.0)
                if rotation < args.min_rotation_rad:
                    raise RuntimeError(
                        f"rotation {rotation:.6f} rad is below threshold {args.min_rotation_rad:.6f} rad"
                    )
                marker_time_reached = (
                    completion.simulation_time_ns is not None
                    and last_sample_ns is not None
                    and last_sample_ns >= completion.simulation_time_ns
                )
                drained = marker_time_reached or (
                    completion_seen_at is not None
                    and time.monotonic() - completion_seen_at >= COMPLETION_DRAIN_S
                )
                if drained:
                    if not episode_open or frames <= 0:
                        raise RuntimeError("successful hover run produced no complete frames")
                    writer.commit_episode()
                    print(
                        f"[IL] hover episode committed: frames={frames}, rotation={rotation:.6f} rad",
                        flush=True,
                    )
                    episode_open = False
                    writer.finalize()
                    writer_finalized = True
                    return 0

            if time.monotonic() - started_at > args.timeout_s:
                raise TimeoutError("timed out waiting for hover completion")
    except KeyboardInterrupt:
        return 130
    finally:
        if episode_open:
            writer.abort_episode()
        if not writer_finalized:
            try:
                writer.finalize()
            except Exception:
                pass
        writer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
