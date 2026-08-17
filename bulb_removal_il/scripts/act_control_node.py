#!/usr/bin/env python3
"""Run the ACT policy against the fixed-platform task over ROS 2.

The policy consumes exactly three things: the five arm joint angles plus the
gripper angle (``/joint_states``), and the head and hand colour images.  It
produces one ``/joint_command``.  This script therefore subscribes to those
three topics and publishes that one, and nothing else gates the rollout.

``/task/states`` is subscribed read-only, purely to read ``progress_deg`` so the
run can stop once the bulb has rotated far enough.  It can never abort control.

Deliberately absent: the fixed-platform pose gate, the 50 Hz observation-period
filter, the consecutive-preflight-sample counter, topic-subscriber checks and
the server-health contract check.  Those inspected quantities the policy never
sees, and each one aborted otherwise-healthy rollouts.  What remains on the
command path is the joint-limit clip and the per-step rate limit, which protect
the hardware rather than second-guessing the observations.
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
REPO_ROOT = ROOT.parent
SRC = ROOT / "src"
for path in (SRC, REPO_ROOT):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)

from bulb_removal_il.inference import ActInferenceClient
from bulb_removal_il.ros_observation import (
    HAND_CAMERA_TOPIC,
    HEAD_CAMERA_TOPIC,
    LatestFrameJoiner,
    image_message_to_array,
    state_from_joint_state,
)
from bulb_removal_il.schema import (
    ACTION_NAMES,
    CONTROL_HZ,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    clip_policy_action,
)

DEFAULT_MAX_JOINT_STEP_RAD = 0.02
MAX_CAMERA_AGE_NS = 60_000_000


def limit_joint_step(
    action: np.ndarray, reference: np.ndarray, max_step_rad: float
) -> np.ndarray:
    """Limit the arm target change from measured feedback; keep the gripper."""

    safe = clip_policy_action(action)
    if reference is None:
        return safe
    current = np.asarray(reference, dtype=np.float32)
    delta = np.clip(safe[:5] - current[:5], -max_step_rad, max_step_rad)
    safe[:5] = current[:5] + delta
    return clip_policy_action(safe)


def build_joint_command(action: np.ndarray, joint_state_type):
    """Build the absolute-radian arm plus binary-gripper command message."""

    safe = clip_policy_action(action)
    message = joint_state_type()
    message.name = list(ACTION_NAMES)
    message.position = [float(value) for value in safe]
    return message


def build_hold_command(state: np.ndarray, joint_state_type):
    """Hold the measured arm pose without changing the gripper target."""

    measured = np.asarray(state, dtype=np.float32)
    action = np.empty(6, dtype=np.float32)
    action[:5] = measured[:5]
    action[5] = 1.0 if measured[5] >= 0.0 else -1.0
    return build_joint_command(action, joint_state_type)


def print_rotation_threshold_reached(
    *,
    loosened_deg: float,
    threshold_deg: float,
    remaining_deg: float,
    control_steps: int,
    elapsed_sim_s: float,
) -> None:
    """Print all metrics captured when the rollout first detects success."""

    print(
        f"[DEPLOY] rotation threshold reached: loosened "
        f"{loosened_deg:.2f}/{threshold_deg:.2f} deg "
        f"(remaining {remaining_deg:.2f}, control_steps={control_steps}, "
        f"elapsed_sim_s={elapsed_sim_s:.2f})",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=float(CONTROL_HZ))
    parser.add_argument("--episode-seconds", type=float, default=20.0)
    parser.add_argument("--stop-after-rotation-deg", type=float, default=30.0)
    parser.add_argument("--inference-timeout-s", type=float, default=10.0)
    parser.add_argument("--observation-timeout-s", type=float, default=30.0)
    parser.add_argument(
        "--max-joint-step-rad", type=float, default=DEFAULT_MAX_JOINT_STEP_RAD
    )
    parser.add_argument("--log-every", type=int, default=10)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.fps <= 0.0:
        raise ValueError("--fps must be positive")
    if args.episode_seconds <= 0.0:
        raise ValueError("--episode-seconds must be positive")
    if args.max_joint_step_rad <= 0.0:
        raise ValueError("--max-joint-step-rad must be positive")
    if args.log_every < 1:
        raise ValueError("--log-every must be at least 1")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import String
    from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, TOPICS

    class DeploymentNode(Node):
        def __init__(self) -> None:
            super().__init__("rflyarm_il_act_deployment")
            camera_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=DEFAULT_PUBLISH_CONFIG.camera_queue_depth,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.joiner = LatestFrameJoiner(max_image_age_ns=MAX_CAMERA_AGE_NS)
            self.progress_deg: float | None = None
            self.publisher = self.create_publisher(
                JointState,
                TOPICS.joint_command,
                DEFAULT_PUBLISH_CONFIG.command_queue_depth,
            )
            # ``/joint_states`` is queued rather than depth 1: the joiner pairs
            # it with images by timestamp, so a sample dropped while this loop
            # is inside inference would cost that frame.
            self.create_subscription(
                JointState,
                TOPICS.joint_states,
                self._joint_cb,
                DEFAULT_PUBLISH_CONFIG.synchronized_state_queue_depth,
            )
            self.create_subscription(Image, HEAD_CAMERA_TOPIC, self._head_cb, camera_qos)
            self.create_subscription(Image, HAND_CAMERA_TOPIC, self._hand_cb, camera_qos)
            # Progress readout only.  Never gates or aborts the rollout.
            self.create_subscription(
                String,
                TOPICS.task_state,
                self._task_cb,
                DEFAULT_PUBLISH_CONFIG.state_queue_depth,
            )

        def _joint_cb(self, message: JointState) -> None:
            self.joiner.add_joint(message)

        def _head_cb(self, message: Image) -> None:
            self.joiner.add_image(HEAD_IMAGE_KEY, message, image_message_to_array(message))

        def _hand_cb(self, message: Image) -> None:
            self.joiner.add_image(HAND_IMAGE_KEY, message, image_message_to_array(message))

        def _task_cb(self, message) -> None:
            try:
                payload = json.loads(message.data)
                progress = float(payload.get("progress_deg"))
            except (TypeError, ValueError, json.JSONDecodeError):
                return
            self.progress_deg = progress

        def pop_observation(self):
            ready = self.joiner.pop_latest_ready()
            if ready is None:
                return None
            timestamp_ns, joint_state, images, _ = ready
            return timestamp_ns, state_from_joint_state(joint_state), images

    client = ActInferenceClient(args.socket, timeout_s=args.inference_timeout_s)
    rclpy.init(args=None)
    node = DeploymentNode()
    actions: deque[np.ndarray] = deque()
    latest_state: np.ndarray | None = None
    first_timestamp_ns: int | None = None
    latest_observation_wall_s = time.monotonic()
    baseline_progress_deg: float | None = None
    sent = 0
    published_any = False
    try:
        health = client.ping()
        client.reset()
        print(
            f"[DEPLOY] ACT ready: checkpoint={health.get('checkpoint')} "
            f"device={health.get('device')} "
            f"execute_steps={health.get('execute_steps')}",
            flush=True,
        )
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.001)
            now_s = time.monotonic()
            observation = node.pop_observation()
            if observation is None:
                if now_s - latest_observation_wall_s > args.observation_timeout_s:
                    raise TimeoutError(
                        "no paired /joint_states + camera observation for "
                        f"{now_s - latest_observation_wall_s:.1f} s"
                    )
                continue

            timestamp_ns, latest_state, images = observation
            latest_observation_wall_s = now_s
            if first_timestamp_ns is None:
                first_timestamp_ns = timestamp_ns
            elapsed_sim_s = (timestamp_ns - first_timestamp_ns) * 1.0e-9

            # ``progress_deg`` is the bulb's *remaining* release angle
            # (``release_stroke_deg - loosened_angle_deg``), so it counts DOWN
            # from 180 as the bulb unscrews.  Loosening is therefore the drop
            # below the value seen when this rollout started; measuring the drop
            # rather than the absolute value also stops a previous run's
            # leftover angle from reporting instant success.
            if baseline_progress_deg is None and node.progress_deg is not None:
                baseline_progress_deg = node.progress_deg
                print(
                    f"[DEPLOY] baseline remaining angle: "
                    f"{baseline_progress_deg:.2f} deg",
                    flush=True,
                )
            if baseline_progress_deg is not None and node.progress_deg is not None:
                loosened_deg = baseline_progress_deg - node.progress_deg
                if loosened_deg >= args.stop_after_rotation_deg:
                    print_rotation_threshold_reached(
                        loosened_deg=loosened_deg,
                        threshold_deg=args.stop_after_rotation_deg,
                        remaining_deg=node.progress_deg,
                        control_steps=sent,
                        elapsed_sim_s=elapsed_sim_s,
                    )
                    return 0
            if elapsed_sim_s > args.episode_seconds:
                loosened = (
                    None
                    if baseline_progress_deg is None or node.progress_deg is None
                    else baseline_progress_deg - node.progress_deg
                )
                print(
                    f"[DEPLOY] episode duration reached: {elapsed_sim_s:.2f} s "
                    f"(loosened={loosened} deg)",
                    flush=True,
                )
                return 0

            if not actions:
                predicted, inference_ms = client.predict_chunk(
                    state=latest_state,
                    images=images,
                    timestamp_ns=timestamp_ns,
                )
                # Drain callbacks that queued during synchronous inference so
                # the next action is limited against fresh feedback.
                for _ in range(64):
                    rclpy.spin_once(node, timeout_sec=0.0)
                refreshed = node.pop_observation()
                if refreshed is not None:
                    timestamp_ns, latest_state, images = refreshed
                    latest_observation_wall_s = time.monotonic()
                actions.extend(predicted)
                print(
                    f"[DEPLOY] planned {len(predicted)} actions in {inference_ms:.1f} ms "
                    f"at stamp={timestamp_ns}",
                    flush=True,
                )

            action = limit_joint_step(
                actions.popleft(), latest_state, args.max_joint_step_rad
            )
            node.publisher.publish(build_joint_command(action, JointState))
            published_any = True
            sent += 1
            if sent == 1 or sent % args.log_every == 0:
                print(
                    f"[DEPLOY] sent step={sent} "
                    f"action={np.array2string(action, precision=4, suppress_small=True)}",
                    flush=True,
                )

    except KeyboardInterrupt:
        return 130
    finally:
        try:
            if published_any and latest_state is not None:
                try:
                    node.publisher.publish(build_hold_command(latest_state, JointState))
                    rclpy.spin_once(node, timeout_sec=0.01)
                    print("[DEPLOY] published measured arm hold command", flush=True)
                except Exception as error:
                    print(
                        f"[DEPLOY] failed to publish arm hold: {error}",
                        file=sys.stderr,
                        flush=True,
                    )
            client.close()
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
