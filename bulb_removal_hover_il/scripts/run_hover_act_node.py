#!/usr/bin/env python3
"""Run the hover ACT policy over ROS 2.

The policy observes platform pose/velocity, measured arm state, and two RGB
streams.  Its six-dimensional output is five absolute active-joint targets
plus a binary gripper command.  The flight controller remains internal to the
simulator; no rotor command is emitted by this node.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
SRC = ROOT / "src"
for import_root in (SRC, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from bulb_removal_hover_il.inference import HoverActInferenceClient
from bulb_removal_hover_il.ros_observation import (
    HAND_CAMERA_TOPIC,
    HEAD_CAMERA_TOPIC,
    LatestHoverFrameJoiner,
    build_state,
    image_message_to_array,
)
from bulb_removal_hover_il.schema import (
    ACTION_NAMES,
    CONTROL_HZ,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    clip_policy_action,
    validate_state,
)

DEFAULT_HOVER_POSITION = (0.06, -0.2, 7.701665)
# Exact timestamp pairing is the primary contract.  A single 50 Hz period is
# allowed only as an explicitly reported BEST_EFFORT camera fallback.
MAX_CAMERA_AGE_NS = 20_000_000
DEFAULT_MAX_JOINT_STEP_RAD = 0.02
DEFAULT_HOVER_STABLE_DURATION_S = 0.20
HOVER_STABLE_POSITION_TOLERANCE_M = 0.01
HOVER_STABLE_ATTITUDE_TOLERANCE = 0.01
HOVER_STABLE_LINEAR_SPEED_M_S = 0.01
HOVER_STABLE_ANGULAR_SPEED_RAD_S = 0.02
MAX_CALLBACK_DRAIN_SPINS = 64
MAX_PENDING_OBSERVATIONS = 32


def limit_joint_step(
    action: np.ndarray, reference: np.ndarray, max_step_rad: float
) -> np.ndarray:
    """Limit active-joint targets against the newest measured feedback."""

    safe = clip_policy_action(action)
    measured = np.asarray(reference, dtype=np.float32)
    if measured.shape != (5,) or not np.isfinite(measured).all():
        raise ValueError(f"joint reference must be a finite 5-D vector, got {measured.shape}")
    delta = np.clip(safe[:5] - measured, -max_step_rad, max_step_rad)
    safe[:5] = measured + delta
    return clip_policy_action(safe)


def build_joint_command(action: np.ndarray, joint_state_type):
    """Build one absolute-radian arm plus binary-gripper command."""

    safe = clip_policy_action(action)
    message = joint_state_type()
    message.name = list(ACTION_NAMES)
    message.position = [float(value) for value in safe]
    return message


def build_hold_command(
    state: np.ndarray, gripper_command: float, joint_state_type
):
    """Hold measured arm joints while preserving the last gripper command."""

    measured = validate_state(state)
    action = np.empty(6, dtype=np.float32)
    action[:5] = measured[12:17]
    action[5] = 1.0 if float(gripper_command) >= 0.0 else -1.0
    return build_joint_command(action, joint_state_type)


def hover_state_is_stable(state: np.ndarray) -> bool:
    """Return whether a v2 platform state satisfies the hover gate."""

    measured = validate_state(state)
    return bool(
        np.linalg.norm(measured[0:3]) <= HOVER_STABLE_POSITION_TOLERANCE_M
        and np.linalg.norm(measured[3:6]) <= HOVER_STABLE_ATTITUDE_TOLERANCE
        and np.linalg.norm(measured[6:9]) <= HOVER_STABLE_LINEAR_SPEED_M_S
        and np.linalg.norm(measured[9:12]) <= HOVER_STABLE_ANGULAR_SPEED_RAD_S
    )


def timestamp_step_count(
    previous_timestamp_ns: int,
    current_timestamp_ns: int,
    period_ns: int,
) -> int:
    """Return the number of control periods between two simulation stamps."""

    if period_ns <= 0:
        raise ValueError("period_ns must be positive")
    delta_ns = int(current_timestamp_ns) - int(previous_timestamp_ns)
    if delta_ns <= 0:
        return 0
    return max(1, int(round(delta_ns / period_ns)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=float(CONTROL_HZ))
    parser.add_argument("--episode-seconds", type=float, default=50.0)
    parser.add_argument("--inference-timeout-s", type=float, default=10.0)
    parser.add_argument("--observation-timeout-s", type=float, default=30.0)
    parser.add_argument("--max-joint-step-rad", type=float, default=DEFAULT_MAX_JOINT_STEP_RAD)
    parser.add_argument(
        "--hover-stable-duration-s",
        type=float,
        default=DEFAULT_HOVER_STABLE_DURATION_S,
        help="simulation-time hover stability gate before the first policy action; 0 disables it",
    )
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--hover-position", type=float, nargs=3, default=DEFAULT_HOVER_POSITION)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.fps <= 0.0 or args.episode_seconds <= 0.0:
        raise ValueError("fps and episode-seconds must be positive")
    if args.inference_timeout_s <= 0.0 or args.observation_timeout_s <= 0.0:
        raise ValueError("inference-timeout-s and observation-timeout-s must be positive")
    if args.max_joint_step_rad <= 0.0:
        raise ValueError("max-joint-step-rad must be positive")
    if args.hover_stable_duration_s < 0.0:
        raise ValueError("hover-stable-duration-s must be non-negative")
    if args.log_every < 1:
        raise ValueError("log-every must be at least 1")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from geometry_msgs.msg import TwistStamped
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import String
    from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, TOPICS

    class DeploymentNode(Node):
        def __init__(self) -> None:
            super().__init__("rflyarm_hover_act_deployment")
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
            self.joiner = LatestHoverFrameJoiner(
                max_image_age_ns=MAX_CAMERA_AGE_NS,
                max_pending=MAX_PENDING_OBSERVATIONS,
            )
            self.progress_deg: float | None = None
            self.error: BaseException | None = None
            self.fallback_image_pairs = 0
            self.max_image_age_ns = 0
            self.joint_publisher = self.create_publisher(
                JointState, TOPICS.joint_command, command_qos
            )
            self.create_subscription(PoseStamped, TOPICS.drone_pose, self._pose, state_qos)
            self.create_subscription(
                TwistStamped, TOPICS.drone_velocity, self._velocity, state_qos
            )
            self.create_subscription(JointState, TOPICS.joint_states, self._joints, state_qos)
            self.create_subscription(Image, HEAD_CAMERA_TOPIC, self._head, camera_qos)
            self.create_subscription(Image, HAND_CAMERA_TOPIC, self._hand, camera_qos)
            self.create_subscription(
                String, TOPICS.task_state, self._task_state, DEFAULT_PUBLISH_CONFIG.state_queue_depth
            )

        def _safe(self, callback, *values) -> None:
            try:
                callback(*values)
            except BaseException as error:
                self.error = error

        def _pose(self, message: PoseStamped) -> None:
            self._safe(self.joiner.add_pose, message)

        def _joints(self, message: JointState) -> None:
            self._safe(self.joiner.add_joint, message)

        def _velocity(self, message: TwistStamped) -> None:
            self._safe(self.joiner.add_velocity, message)

        def _head(self, message: Image) -> None:
            self._safe(self.joiner.add_image, HEAD_IMAGE_KEY, message, image_message_to_array(message))

        def _hand(self, message: Image) -> None:
            self._safe(self.joiner.add_image, HAND_IMAGE_KEY, message, image_message_to_array(message))

        def _task_state(self, message: String) -> None:
            try:
                payload = json.loads(message.data)
                progress = float(payload.get("progress_deg"))
            except (TypeError, ValueError, json.JSONDecodeError):
                return
            if np.isfinite(progress):
                self.progress_deg = progress

        def pop_observation(self):
            ready = self.joiner.pop_latest_ready()
            if ready is None:
                return None
            if self.joiner.last_used_fallback:
                self.fallback_image_pairs += 1
            self.max_image_age_ns = max(
                self.max_image_age_ns, int(self.joiner.last_image_age_ns)
            )
            timestamp_ns, pose, joints, velocity, images = ready
            state = build_state(
                pose,
                joints,
                hover_position=tuple(float(value) for value in args.hover_position),
                velocity_message=velocity,
            )
            return timestamp_ns, validate_state(state), images

    client = HoverActInferenceClient(args.socket, timeout_s=args.inference_timeout_s)
    rclpy.init(args=None)
    node = DeploymentNode()
    pending_actions: deque[np.ndarray] = deque()
    latest_state: np.ndarray | None = None
    latest_images: dict[str, np.ndarray] | None = None
    last_action: np.ndarray | None = None
    first_timestamp_ns: int | None = None
    last_control_timestamp_ns: int | None = None
    latest_observation_wall_s = time.monotonic()
    baseline_progress_deg: float | None = None
    period_ns = max(1, int(round(1.0e9 / args.fps)))
    sent = 0
    published_any = False
    skipped_simulation_steps = 0
    clipped_actions = 0
    suppressed_gripper_reopens = 0
    gripper_latched_closed = False
    inference_count = 0

    def drain_latest_observation():
        """Process a bounded amount of ROS work and keep only the newest pair."""

        newest = None
        for _ in range(MAX_CALLBACK_DRAIN_SPINS):
            rclpy.spin_once(node, timeout_sec=0.0)
            if node.error is not None:
                raise RuntimeError("hover ACT ROS callback failed") from node.error
            candidate = node.pop_observation()
            if candidate is not None:
                newest = candidate
        return newest

    def wait_for_stable_observation():
        """Wait for a fresh, continuously stable hover interval in sim time."""

        stable_since_ns: int | None = None
        started_wall_s = time.monotonic()
        newest = None
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.001)
            now_s = time.monotonic()
            if node.error is not None:
                raise RuntimeError("hover ACT ROS callback failed") from node.error
            candidate = node.pop_observation()
            if candidate is None:
                if now_s - started_wall_s > args.observation_timeout_s:
                    raise TimeoutError(
                        "no complete hover observation while waiting for stable hover "
                        f"for {now_s - started_wall_s:.1f} s"
                    )
                continue
            newest = candidate
            timestamp_ns, state, _images = candidate
            if args.hover_stable_duration_s <= 0.0:
                return candidate
            if hover_state_is_stable(state):
                if stable_since_ns is None:
                    stable_since_ns = timestamp_ns
                if timestamp_ns - stable_since_ns >= int(
                    round(args.hover_stable_duration_s * 1.0e9)
                ):
                    return candidate
            else:
                stable_since_ns = None
        return newest

    def check_episode_timeout(timestamp_ns: int) -> bool:
        if first_timestamp_ns is None:
            return False
        elapsed_sim_s = (timestamp_ns - first_timestamp_ns) * 1.0e-9
        if elapsed_sim_s <= args.episode_seconds:
            return False
        loosened = (
            None
            if baseline_progress_deg is None or node.progress_deg is None
            else baseline_progress_deg - node.progress_deg
        )
        print(
            f"[DEPLOY] episode duration reached: {elapsed_sim_s:.2f} s "
            f"(loosened={loosened} deg, sent={sent}, inferences={inference_count}, "
            f"skipped_observations={skipped_simulation_steps}, clipped={clipped_actions}, "
            f"reopen_suppressed={suppressed_gripper_reopens}, "
            f"image_fallbacks={node.fallback_image_pairs})",
            flush=True,
        )
        return True

    try:
        health = client.ping()
        effective_execute_steps = int(health.get("execute_steps", -1))
        if effective_execute_steps <= 0:
            raise RuntimeError("inference service returned an invalid execute_steps value")
        print(
            f"[DEPLOY] hover ACT ready: contract={health.get('dataset_contract')} "
            f"checkpoint={health.get('checkpoint')} device={health.get('device')} "
            f"execute_steps={effective_execute_steps} requested_fps={args.fps:.3f} "
            f"max_joint_step={args.max_joint_step_rad:.6f} rad "
            f"stable_gate={args.hover_stable_duration_s:.3f} s",
            flush=True,
        )

        initial_observation = wait_for_stable_observation()
        if initial_observation is None:
            raise RuntimeError("ROS stopped before a stable hover observation was received")
        client.reset()
        timestamp_ns, latest_state, latest_images = initial_observation
        first_timestamp_ns = timestamp_ns
        latest_observation_wall_s = time.monotonic()
        print(
            f"[DEPLOY] stable hover gate passed at stamp={timestamp_ns}: "
            f"position_error={np.linalg.norm(latest_state[0:3]):.5f} m "
            f"linear_speed={np.linalg.norm(latest_state[6:9]):.5f} m/s "
            f"angular_speed={np.linalg.norm(latest_state[9:12]):.5f} rad/s",
            flush=True,
        )

        observation = initial_observation
        while rclpy.ok():
            if observation is None:
                rclpy.spin_once(node, timeout_sec=0.001)
                now_s = time.monotonic()
                if node.error is not None:
                    raise RuntimeError("hover ACT ROS callback failed") from node.error
                observation = node.pop_observation()
                if observation is None:
                    if now_s - latest_observation_wall_s > args.observation_timeout_s:
                        raise TimeoutError(
                            "no complete /drone/pose + /drone/velocity + /joint_states + "
                            "camera observation for "
                            f"{now_s - latest_observation_wall_s:.1f} s"
                        )
                    continue

            timestamp_ns, latest_state, latest_images = observation
            observation = None
            latest_observation_wall_s = time.monotonic()
            if last_control_timestamp_ns is not None:
                if timestamp_ns <= last_control_timestamp_ns:
                    continue
                observed_steps = timestamp_step_count(
                    last_control_timestamp_ns, timestamp_ns, period_ns
                )
                if observed_steps > 1:
                    skipped_simulation_steps += observed_steps - 1
            if baseline_progress_deg is None and node.progress_deg is not None:
                baseline_progress_deg = node.progress_deg
                print(
                    f"[DEPLOY] baseline remaining angle: {baseline_progress_deg:.2f} deg",
                    flush=True,
                )
            if check_episode_timeout(timestamp_ns):
                return 0

            if not pending_actions:
                if latest_images is None:
                    raise RuntimeError("complete observation has no image payload")
                request_timestamp_ns = timestamp_ns
                predicted, inference_ms = client.predict_chunk(
                    state=latest_state,
                    images=latest_images,
                    timestamp_ns=request_timestamp_ns,
                )
                inference_count += 1
                pending_actions.extend(predicted)
                refreshed = drain_latest_observation()
                if refreshed is not None:
                    timestamp_ns, latest_state, latest_images = refreshed
                    latest_observation_wall_s = time.monotonic()
                    if check_episode_timeout(timestamp_ns):
                        return 0
                print(
                    f"[DEPLOY] planned {len(predicted)} actions in {inference_ms:.1f} ms "
                    f"request_stamp={request_timestamp_ns} current_stamp={timestamp_ns}",
                    flush=True,
                )

            raw_action = pending_actions.popleft()
            clipped_reference = clip_policy_action(raw_action)
            action = limit_joint_step(
                raw_action,
                latest_state[12:17],
                args.max_joint_step_rad,
            )
            if action[5] < 0.0:
                gripper_latched_closed = True
            elif gripper_latched_closed:
                action[5] = -1.0
                suppressed_gripper_reopens += 1
            if not np.allclose(action[:5], clipped_reference[:5], atol=1.0e-7):
                clipped_actions += 1
            node.joint_publisher.publish(build_joint_command(action, JointState))
            last_action = action.copy()
            published_any = True
            sent += 1
            last_control_timestamp_ns = timestamp_ns
            if node.joiner.last_used_fallback and (sent == 1 or sent % args.log_every == 0):
                print(
                    f"[DEPLOY] warning: image fallback age={node.max_image_age_ns / 1.0e6:.1f} ms "
                    f"count={node.fallback_image_pairs}",
                    flush=True,
                )
            if sent == 1 or sent % args.log_every == 0:
                print(
                    f"[DEPLOY] sent step={sent} stamp={timestamp_ns} "
                    f"action={np.array2string(action, precision=4, suppress_small=True)} "
                    f"skipped_observations={skipped_simulation_steps} "
                    f"clipped={clipped_actions}",
                    flush=True,
                )
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            if published_any and latest_state is not None:
                try:
                    assert last_action is not None
                    node.joint_publisher.publish(
                        build_hold_command(latest_state, last_action[5], JointState)
                    )
                    rclpy.spin_once(node, timeout_sec=0.01)
                    print("[DEPLOY] published final joint and gripper hold", flush=True)
                except Exception as error:
                    print(f"[DEPLOY] failed to publish arm hold: {error}", file=sys.stderr, flush=True)
            client.close()
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
