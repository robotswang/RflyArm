#!/usr/bin/env python3
"""Record synchronized measured-joint hover demonstrations for ACT."""

from __future__ import annotations

import argparse
import os
import sys
import time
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

from bulb_removal_hover_il.dataset.capture import (
    CAPTURE_HANDSHAKE_SCHEMA,
    EXPECTED_SAMPLE_PERIOD_NS,
    CompletionResult,
    EpisodeMetrics,
    StrictSampleClock,
    _read_capture_handshake,
    _read_completion_marker,
    _write_json_atomic,
)

COMPLETION_DRAIN_S = 0.75
# One ``rclpy.spin_once`` dispatches at most one callback.  A complete frame
# has five timestamped streams, so calling it once per loop cannot keep up with
# a 50 Hz producer.  Drain a bounded batch on a persistent executor instead.
ROS_FIRST_CALLBACK_TIMEOUT_S = 0.005
ROS_CALLBACK_DRAIN_BUDGET = 64


def _spin_and_drain(executor, *, timeout_s: float = ROS_FIRST_CALLBACK_TIMEOUT_S) -> int:
    """Dispatch one possibly-blocking callback and then pending callbacks.

    The bounded non-blocking tail prevents starvation if publishers are
    continuously active, while 64 callbacks cover more than twelve 50 Hz
    frames (five streams per frame) per recorder loop.
    """

    executor.spin_once(timeout_sec=float(timeout_s))
    dispatched = 1
    for _ in range(ROS_CALLBACK_DRAIN_BUDGET - 1):
        executor.spin_once(timeout_sec=0.0)
        dispatched += 1
    return dispatched


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--completion-marker", type=Path, required=True)
    parser.add_argument("--capture-handshake", type=Path, required=True)
    parser.add_argument("--episode-result", type=Path, required=True)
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
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Float64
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
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.create_subscription(
                PoseStamped, TOPICS.drone_pose, self._pose, state_qos
            )
            from geometry_msgs.msg import TwistStamped
            self.create_subscription(
                TwistStamped, DRONE_VELOCITY_TOPIC, self._velocity, state_qos
            )
            self.create_subscription(
                JointState, TOPICS.joint_states, self._joints, state_qos
            )
            # ACT sends joint and gripper targets together. Demonstrations can
            # move the gripper independently while the arm follows a trajectory.
            self.create_subscription(
                Float64, TOPICS.gripper_command, self._gripper_command, command_qos
            )
            self.create_subscription(
                JointState,
                TOPICS.joint_command,
                self._joint_command,
                command_qos,
            )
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

        def _set_gripper(self, value: float) -> None:
            if not np.isfinite(value) or not 1.0e-5 <= abs(value) <= 1.0:
                raise ValueError("gripper command must be normalized and non-zero")
            self.last_gripper_command = 1.0 if value > 0.0 else -1.0

        def _gripper_command(self, message: Float64) -> None:
            self._safe(self._set_gripper, message.data)

        def _joint_command(self, message: JointState) -> None:
            try:
                if len(message.name) != len(message.position):
                    raise ValueError(
                        "joint command name and position arrays must have equal length"
                    )
                for name, value in zip(message.name, message.position):
                    if str(name) != "gripper":
                        continue
                    self._set_gripper(float(value))
            except BaseException as error:
                self.error = error

        def _head(self, message: Image) -> None:
            # Keep the ROS callback O(1): decoding/copying a 640x480 image can
            # take long enough to starve the other synchronized streams.
            # Store the message object and decode only for a frame that has
            # already joined on all five timestamps.
            self._safe(
                self.joiner.add,
                "observation.images.head",
                message,
            )

        def _hand(self, message: Image) -> None:
            self._safe(
                self.joiner.add,
                "observation.images.hand",
                message,
            )

    writer = DatasetWriterClient(args.socket)
    expected_episode_index = int(writer.ping()["episodes"])
    rclpy.init(args=None)
    node = RecorderNode()
    # Keep one executor attached to the node for the lifetime of the capture.
    # ``rclpy.spin_once(node)`` otherwise adds/removes the node on every call,
    # and each call can dispatch only one callback.  A persistent executor
    # avoids that churn while ``_spin_and_drain`` bounds callback work per loop.
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    writer_finalized = False
    episode_open = False
    frames = 0
    sample_clock = StrictSampleClock()
    episode_metrics = EpisodeMetrics()
    capture_start_ns: int | None = None
    latest_source_timestamp_ns: int | None = None
    handshake_armed = False
    completion: CompletionResult | None = None
    completion_seen_at: float | None = None
    started_at = time.monotonic()
    try:
        while rclpy.ok():
            # Dispatch one callback with a short wait, then drain a bounded
            # batch.  A complete frame has five timestamped streams; one
            # callback per loop cannot keep up with a 50 Hz producer and can
            # manufacture apparent 40 ms source gaps by overflowing DDS
            # history.
            _spin_and_drain(executor)
            if node.error is not None:
                raise RuntimeError("hover recorder callback failed") from node.error

            handshake = _read_capture_handshake(args.capture_handshake)
            if handshake is not None:
                if handshake.state == "ready" and not handshake_armed:
                    _write_json_atomic(
                        args.capture_handshake,
                        {
                            "schema": CAPTURE_HANDSHAKE_SCHEMA,
                            "state": "armed",
                            "recorder_pid": os.getpid(),
                            "written_at_unix_s": time.time(),
                        },
                    )
                    handshake_armed = True
                    print(
                        "[IL] hover recorder armed after explicit ready marker",
                        flush=True,
                    )
                elif handshake.state == "started":
                    if not handshake_armed:
                        raise RuntimeError(
                            "capture started before the recorder was armed"
                        )
                    if handshake.started_simulation_time_ns is None:
                        raise RuntimeError(
                            "started capture handshake has no simulation timestamp"
                        )
                    if capture_start_ns is None:
                        capture_start_ns = handshake.started_simulation_time_ns
                        if (
                            latest_source_timestamp_ns is not None
                            and latest_source_timestamp_ns
                            > capture_start_ns + EXPECTED_SAMPLE_PERIOD_NS
                        ):
                            raise RuntimeError(
                                "recorder observed no source sample near capture boundary: "
                                f"boundary={capture_start_ns}, "
                                f"latest_observed={latest_source_timestamp_ns}"
                            )
                    elif capture_start_ns != handshake.started_simulation_time_ns:
                        raise RuntimeError(
                            "capture start timestamp changed during an episode"
                        )

            # Once armed, retain complete samples in the joiner until the
            # simulator publishes the exact start boundary.  This prevents a
            # fast recorder from discarding the boundary frame during the
            # ready/armed/started file exchange.
            ready = (
                None
                if handshake_armed and capture_start_ns is None
                else node.joiner.peek_ready()
            )
            while (
                ready is not None
                and capture_start_ns is not None
                and ready[0] < capture_start_ns
            ):
                timestamp_ns, _sample = ready
                node.joiner.mark_emitted(timestamp_ns)
                latest_source_timestamp_ns = timestamp_ns
                ready = node.joiner.peek_ready()
            if ready is not None:
                timestamp_ns, sample = ready
                if capture_start_ns is not None and timestamp_ns >= capture_start_ns:
                    expected_period_ns = sample_clock.period_ns
                    if sample_clock.last_timestamp_ns is None:
                        phase_ns = timestamp_ns - capture_start_ns
                        if phase_ns not in (0, expected_period_ns):
                            raise RuntimeError(
                                "first source sample is not on the capture grid: "
                                f"boundary={capture_start_ns}, first={timestamp_ns}"
                            )
                    previous_timestamp_ns = sample_clock.last_timestamp_ns
                    expected_timestamp_ns = (
                        previous_timestamp_ns + expected_period_ns
                        if previous_timestamp_ns is not None
                        else None
                    )
                    try:
                        sample_clock.accept(timestamp_ns)
                    except RuntimeError as error:
                        missing_streams = (
                            node.joiner.missing_streams(expected_timestamp_ns)
                            if expected_timestamp_ns is not None
                            else ()
                        )
                        pending_bounds = node.joiner.pending_timestamp_bounds()
                        raise RuntimeError(
                            f"{error}; expected_timestamp_ns={expected_timestamp_ns}; "
                            f"missing_streams_at_expected={list(missing_streams)}; "
                            f"pending_timestamp_bounds={pending_bounds}"
                        ) from error
                # Consume a complete frame only after its strict source stamp
                # has passed validation.  Keeping the frame pending on error
                # makes the missing-stream/bounds diagnostics reflect the
                # actual queue state at the failed timestamp.
                node.joiner.mark_emitted(timestamp_ns)
                latest_source_timestamp_ns = timestamp_ns
                if capture_start_ns is not None and timestamp_ns >= capture_start_ns:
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
                        "observation.images.head": image_message_to_array(
                            sample["observation.images.head"]
                        ),
                        "observation.images.hand": image_message_to_array(
                            sample["observation.images.hand"]
                        ),
                    }
                    if not episode_open:
                        writer.begin_episode()
                        episode_open = True
                        frames = 0
                        print(
                            "[IL] hover episode capture started at "
                            f"{timestamp_ns} ns (boundary={capture_start_ns} ns)",
                            flush=True,
                        )
                    writer.add_frame(
                        state=state, action=action, images=images, task=TASK_DESCRIPTION
                    )
                    episode_metrics.add(timestamp_ns, state)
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
                        f"rotation {rotation:.6f} rad is below threshold "
                        f"{args.min_rotation_rad:.6f} rad"
                    )
                marker_time_reached = (
                    completion.simulation_time_ns is not None
                    and sample_clock.last_timestamp_ns is not None
                    and sample_clock.last_timestamp_ns >= completion.simulation_time_ns
                )
                drained = marker_time_reached or (
                    completion_seen_at is not None
                    and time.monotonic() - completion_seen_at >= COMPLETION_DRAIN_S
                )
                if drained:
                    if not episode_open or frames <= 0:
                        raise RuntimeError("successful hover run produced no complete frames")
                    result_payload: dict[str, object] = {
                        "schema": "rflyarm_hover_episode_result_v1",
                        "episode_index": expected_episode_index,
                        "rotation_rad": rotation,
                        "capture_boundary_simulation_time_ns": capture_start_ns,
                        "metrics": episode_metrics.to_payload(),
                        "simulator_metrics": completion.metrics,
                        "written_at_unix_s": time.time(),
                    }
                    # Persist the recovery sidecar first.  If save_episode()
                    # succeeds but the launcher is interrupted immediately
                    # afterwards, the manifest can reconstruct this entry.
                    _write_json_atomic(args.episode_result, result_payload)
                    episode_index = writer.commit_episode()
                    if episode_index != expected_episode_index:
                        raise RuntimeError(
                            f"writer committed episode {episode_index}, expected "
                            f"{expected_episode_index}"
                        )
                    print(
                        f"[IL] hover episode committed: frames={frames}, "
                        f"rotation={rotation:.6f} rad",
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
        try:
            executor.remove_node(node)
        except Exception:
            pass
        node.destroy_node()
        try:
            executor.shutdown(timeout_sec=1.0)
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
