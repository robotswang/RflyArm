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
from bulb_removal_hover_il.hover_control import (
    DEFAULT_SAFETY_ABORT_DURATION_S,
    DEFAULT_SAFETY_ANGULAR_SPEED_RAD_S,
    DEFAULT_SAFETY_ATTITUDE_ERROR,
    DEFAULT_SAFETY_HOLD_DURATION_S,
    DEFAULT_SAFETY_LINEAR_SPEED_M_S,
    DEFAULT_SAFETY_POSITION_ERROR_M,
    DEFAULT_SAFETY_RECOVERY_DURATION_S,
    DEFAULT_SUCCESS_ROTATION_DEG,
    HOVER_ARM_SPEED_CANDIDATES_RAD_S,
    HOVER_PLATFORM_NOMINAL_POSITION,
    joint_step_for_rate,
    resolve_hover_arm_speed_config,
    resolve_platform_offset_args,
)
from bulb_removal_hover_il.schema import (
    CONTROL_HZ,
    clip_policy_action,
)

from bulb_removal_hover_il.inference.control import (
    DEMONSTRATED_JOINT_FLOOR_RAD,
    apply_demonstrated_floor,
    build_hold_command,
    build_joint_command,
    episode_timeout_exit_code,
    hold_action_from_state,
    hover_state_is_stable,
    limit_joint_step,
    loosened_degrees_from_baseline,
    platform_safety_violations,
    timestamp_step_count,
)

DEFAULT_HOVER_POSITION = HOVER_PLATFORM_NOMINAL_POSITION
DEFAULT_MAX_JOINT_STEP_RAD = joint_step_for_rate(
    resolve_hover_arm_speed_config().command_speed_rad_s,
    CONTROL_HZ,
)
DEFAULT_HOVER_STABLE_DURATION_S = 0.20
MAX_CALLBACK_DRAIN_SPINS = 64


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=float(CONTROL_HZ))
    parser.add_argument("--episode-seconds", type=float, default=50.0)
    parser.add_argument("--inference-timeout-s", type=float, default=10.0)
    parser.add_argument("--observation-timeout-s", type=float, default=30.0)
    parser.add_argument(
        "--arm-speed-rad-s",
        type=float,
        choices=HOVER_ARM_SPEED_CANDIDATES_RAD_S,
        default=resolve_hover_arm_speed_config().command_speed_rad_s,
    )
    parser.add_argument(
        "--max-joint-step-rad",
        type=float,
        default=None,
        help="default: arm-speed-rad-s / fps; explicit values may only be smaller",
    )
    parser.add_argument(
        "--hover-stable-duration-s",
        type=float,
        default=DEFAULT_HOVER_STABLE_DURATION_S,
        help="simulation-time hover stability gate before the first policy action; 0 disables it",
    )
    parser.add_argument(
        "--action-repeat",
        type=int,
        default=1,
        help=(
            "repeat each predicted target this many 50 Hz control cycles; "
            "preserves ACT action order while slowing the trajectory"
        ),
    )
    parser.add_argument(
        "--closed-action-repeat",
        type=int,
        default=None,
        help=(
            "repeat count after a closed-gripper target; default is action-repeat, "
            "allowing the contact/rotation phase to be slowed independently"
        ),
    )
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--hover-position", type=float, nargs=3, default=DEFAULT_HOVER_POSITION)
    parser.add_argument(
        "--platform-offset-m",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        default=None,
        help="known initial airborne platform XY offset in metres",
    )
    parser.add_argument("--platform-offset-x-m", type=float, default=None)
    parser.add_argument("--platform-offset-y-m", type=float, default=None)
    parser.add_argument("--success-rotation-deg", type=float, default=DEFAULT_SUCCESS_ROTATION_DEG)
    parser.add_argument(
        "--safety-position-error-m",
        type=float,
        default=DEFAULT_SAFETY_POSITION_ERROR_M,
    )
    parser.add_argument(
        "--safety-attitude-error",
        type=float,
        default=DEFAULT_SAFETY_ATTITUDE_ERROR,
    )
    parser.add_argument(
        "--safety-linear-speed-m-s",
        type=float,
        default=DEFAULT_SAFETY_LINEAR_SPEED_M_S,
    )
    parser.add_argument(
        "--safety-angular-speed-rad-s",
        type=float,
        default=DEFAULT_SAFETY_ANGULAR_SPEED_RAD_S,
    )
    parser.add_argument(
        "--safety-hold-duration-s",
        type=float,
        default=DEFAULT_SAFETY_HOLD_DURATION_S,
    )
    parser.add_argument(
        "--safety-abort-duration-s",
        type=float,
        default=DEFAULT_SAFETY_ABORT_DURATION_S,
    )
    parser.add_argument(
        "--safety-recovery-duration-s",
        type=float,
        default=DEFAULT_SAFETY_RECOVERY_DURATION_S,
    )
    parser.add_argument(
        "--ignore-platform-safety",
        action="store_true",
        help=(
            "evaluate the platform envelope for reporting only: never hold, "
            "reset, or abort on a violation.  Use this to measure whether the "
            "policy can finish the task at all; the resulting run must not be "
            "reported as a stability result."
        ),
    )
    parser.add_argument(
        "--start-at-sim-time-s",
        type=float,
        default=None,
        help=(
            "begin the policy at this simulation timestamp instead of waiting "
            "for the stability gate.  The v3 recorder restarts the simulator "
            "per episode and always starts capture at 1.12 s, while an "
            "already-running simulator is fully settled and therefore outside "
            "the training distribution"
        ),
    )
    parser.add_argument(
        "--action-floor-rad",
        type=float,
        default=DEMONSTRATED_JOINT_FLOOR_RAD,
        help=(
            "lower bound for arm_joint2/3/5/6, which the demonstrations never "
            "command negative; use --no-action-floor to disable"
        ),
    )
    parser.add_argument(
        "--no-action-floor",
        dest="action_floor_rad",
        action="store_const",
        const=None,
        help="disable the demonstrated-envelope floor",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not np.isfinite(args.fps) or not np.isclose(
        args.fps, CONTROL_HZ, rtol=0.0, atol=1.0e-9
    ):
        raise ValueError(
            f"fps is fixed by the hover contract at {CONTROL_HZ} Hz; got {args.fps!r}"
        )
    if not np.isfinite(args.episode_seconds) or args.episode_seconds <= 0.0:
        raise ValueError("episode-seconds must be finite and positive")
    if (
        not np.isfinite(args.inference_timeout_s)
        or not np.isfinite(args.observation_timeout_s)
        or args.inference_timeout_s <= 0.0
        or args.observation_timeout_s <= 0.0
    ):
        raise ValueError(
            "inference-timeout-s and observation-timeout-s must be finite and positive"
        )
    matched_step = joint_step_for_rate(args.arm_speed_rad_s, args.fps)
    if args.max_joint_step_rad is None:
        args.max_joint_step_rad = matched_step
    if not np.isfinite(args.max_joint_step_rad) or args.max_joint_step_rad <= 0.0:
        raise ValueError("max-joint-step-rad must be finite and positive")
    if args.max_joint_step_rad > matched_step + 1.0e-12:
        raise ValueError(
            "max-joint-step-rad cannot exceed arm-speed-rad-s / fps "
            f"({args.max_joint_step_rad:.6f} > {matched_step:.6f} rad)"
        )
    if (
        not np.isfinite(args.hover_stable_duration_s)
        or args.hover_stable_duration_s < 0.0
    ):
        raise ValueError("hover-stable-duration-s must be finite and non-negative")
    if args.log_every < 1:
        raise ValueError("log-every must be at least 1")
    if args.action_repeat < 1:
        raise ValueError("action-repeat must be at least 1")
    if args.closed_action_repeat is None:
        args.closed_action_repeat = args.action_repeat
    if args.closed_action_repeat < 1:
        raise ValueError("closed-action-repeat must be at least 1")
    if not all(np.isfinite(value) for value in args.hover_position):
        raise ValueError("hover-position must contain three finite values")
    offset_x, offset_y = resolve_platform_offset_args(args)
    # Normalize the pair so downstream callbacks do not need to understand
    # which spelling the caller used.
    args.platform_offset_x_m = offset_x
    args.platform_offset_y_m = offset_y
    safety_limits = (
        args.success_rotation_deg,
        args.safety_position_error_m,
        args.safety_attitude_error,
        args.safety_linear_speed_m_s,
        args.safety_angular_speed_rad_s,
        args.safety_abort_duration_s,
    )
    if not all(np.isfinite(value) and value > 0.0 for value in safety_limits):
        raise ValueError("success and platform safety limits must be finite and positive")
    if (
        not np.isfinite(args.safety_hold_duration_s)
        or not np.isfinite(args.safety_recovery_duration_s)
        or args.safety_hold_duration_s < 0.0
        or args.safety_recovery_duration_s < 0.0
    ):
        raise ValueError("safety hold/recovery durations must be finite and non-negative")
    if args.safety_abort_duration_s < args.safety_hold_duration_s:
        raise ValueError("safety-abort-duration-s must be at least safety-hold-duration-s")
    if args.start_at_sim_time_s is not None:
        start_at = float(args.start_at_sim_time_s)
        if not np.isfinite(start_at) or start_at < 0.0:
            raise ValueError("start-at-sim-time-s must be finite and non-negative")
        args.start_at_sim_time_s = start_at
    if args.action_floor_rad is not None:
        floor = float(args.action_floor_rad)
        if not np.isfinite(floor):
            raise ValueError("action-floor-rad must be finite")
        # A positive floor would push the arm away from the demonstrated start
        # pose, which begins at zero.
        if floor > 0.0:
            raise ValueError("action-floor-rad must not be positive")
        args.action_floor_rad = floor


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)

    import rclpy
    from sensor_msgs.msg import JointState

    from bulb_removal_hover_il.inference.ros_node import DeploymentNode

    client = HoverActInferenceClient(args.socket, timeout_s=args.inference_timeout_s)
    rclpy.init(args=None)
    node = DeploymentNode(tuple(args.hover_position))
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
    safety_event_since_ns: int | None = None
    safety_recovery_since_ns: int | None = None
    safety_holding = False
    safety_hold_commands = 0
    violation_frames = 0
    reported_ignored_violation = False
    gate_bypass_reported = False
    floor_engagements = 0
    maximum_loosened_deg = 0.0
    maximum_platform_position_error_m = 0.0
    maximum_platform_linear_speed_m_s = 0.0
    maximum_platform_angular_speed_rad_s = 0.0

    def platform_position_correction() -> tuple[float, float, float]:
        """Convert nominal-reference state error to the commanded-pose error."""

        return tuple(
            float(HOVER_PLATFORM_NOMINAL_POSITION[index])
            + (float(args.platform_offset_x_m) if index == 0 else float(args.platform_offset_y_m))
            - float(args.hover_position[index])
            for index in range(3)
        )

    def update_platform_metrics(state: np.ndarray) -> None:
        """Accumulate platform disturbance metrics for the deployment report."""

        nonlocal maximum_platform_position_error_m
        nonlocal maximum_platform_linear_speed_m_s
        nonlocal maximum_platform_angular_speed_rad_s
        position_error = np.asarray(state[0:3], dtype=np.float64).copy()
        # The policy state intentionally uses the nominal hover reference.  For
        # reporting, remove the known initial offset so this is the actual
        # deviation from the commanded airborne hover pose.
        correction = platform_position_correction()
        position_error += np.asarray(correction, dtype=np.float64)
        maximum_platform_position_error_m = max(
            maximum_platform_position_error_m,
            float(np.linalg.norm(position_error)),
        )
        maximum_platform_linear_speed_m_s = max(
            maximum_platform_linear_speed_m_s,
            float(np.linalg.norm(state[6:9])),
        )
        maximum_platform_angular_speed_rad_s = max(
            maximum_platform_angular_speed_rad_s,
            float(np.linalg.norm(state[9:12])),
        )

    def print_deployment_summary() -> None:
        """Print one machine-readable-enough final deployment metric line."""

        print(
            "[DEPLOY] summary: "
            f"maximum_platform_position_error={maximum_platform_position_error_m:.6f} m "
            f"maximum_platform_linear_speed={maximum_platform_linear_speed_m_s:.6f} m/s "
            f"maximum_platform_angular_speed={maximum_platform_angular_speed_rad_s:.6f} rad/s "
            f"maximum_loosened={maximum_loosened_deg:.3f} deg "
            f"sent={sent} inferences={inference_count} clipped={clipped_actions} "
            f"safety_hold_commands={safety_hold_commands} "
            f"violation_frames={violation_frames} "
            f"floor_engagements={floor_engagements} "
            f"action_floor={args.action_floor_rad} "
            f"safety_enforced={not args.ignore_platform_safety} "
            f"image_fallbacks={node.fallback_image_pairs}",
            flush=True,
        )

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

    def publish_current_hold(
        timestamp_ns: int,
        reason: str,
        *,
        safety_hold: bool = False,
    ) -> None:
        """Publish a measured-position hold and update local command state."""

        nonlocal last_action, published_any, last_control_timestamp_ns
        nonlocal safety_hold_commands
        if latest_state is None:
            raise RuntimeError("cannot publish a hold without a measured state")
        gripper_command = (
            float(last_action[5]) if last_action is not None else float(latest_state[17])
        )
        hold_action = hold_action_from_state(latest_state, gripper_command)
        node.joint_publisher.publish(build_joint_command(hold_action, JointState))
        last_action = hold_action.copy()
        published_any = True
        last_control_timestamp_ns = int(timestamp_ns)
        if safety_hold:
            safety_hold_commands += 1
        if safety_hold_commands == 1 or not safety_hold:
            print(
                f"[DEPLOY] published measured arm hold: reason={reason} "
                f"stamp={timestamp_ns}",
                flush=True,
            )

    def wait_for_stable_observation():
        """Wait for a fresh, continuously stable hover interval in sim time."""

        nonlocal gate_bypass_reported
        stable_since_ns: int | None = None
        started_wall_s = time.monotonic()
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
            timestamp_ns, state, _images = candidate
            if args.start_at_sim_time_s is not None:
                # Match the recorder's capture phase instead of a settled
                # platform.  The recorder restarts the simulator per episode,
                # so its first frame always carries the launch transient.
                target_ns = int(round(args.start_at_sim_time_s * 1.0e9))
                if timestamp_ns < target_ns:
                    continue
                print(
                    "[DEPLOY] starting at simulation phase "
                    f"{timestamp_ns / 1.0e9:.3f} s "
                    f"(requested >= {args.start_at_sim_time_s:.3f} s)",
                    flush=True,
                )
                return candidate
            if args.hover_stable_duration_s <= 0.0:
                return candidate
            if args.ignore_platform_safety:
                # The gate exists to protect an enforced run from starting in a
                # already-disturbed state.  With enforcement off, waiting for it
                # would only stall a diagnostic run behind residual drift.
                if not gate_bypass_reported:
                    gate_bypass_reported = True
                    print(
                        "[DEPLOY] stability gate bypassed because platform safety "
                        "enforcement is disabled",
                        flush=True,
                    )
                return candidate
            if hover_state_is_stable(
                state,
                platform_offset_m=platform_position_correction(),
            ):
                if stable_since_ns is None:
                    stable_since_ns = timestamp_ns
                if timestamp_ns - stable_since_ns >= int(
                    round(args.hover_stable_duration_s * 1.0e9)
                ):
                    return candidate
            else:
                stable_since_ns = None
        # If ROS shuts down before the stability interval completes, do not
        # treat the last (possibly unstable) sample as a valid gate result.
        return None

    def check_episode_timeout(timestamp_ns: int) -> int:
        timeout_code = episode_timeout_exit_code(
            first_timestamp_ns,
            timestamp_ns,
            args.episode_seconds,
        )
        if timeout_code == 0:
            return 0
        assert first_timestamp_ns is not None
        elapsed_sim_s = (timestamp_ns - first_timestamp_ns) * 1.0e-9
        loosened = (
            None
            if baseline_progress_deg is None or node.progress_deg is None
            else loosened_degrees_from_baseline(
                baseline_progress_deg,
                node.progress_deg,
            )
        )
        print(
            f"[DEPLOY] episode duration reached: {elapsed_sim_s:.2f} s "
            f"(loosened={loosened} deg, sent={sent}, inferences={inference_count}, "
            f"skipped_observations={skipped_simulation_steps}, clipped={clipped_actions}, "
            f"reopen_suppressed={suppressed_gripper_reopens}, "
            f"image_fallbacks={node.fallback_image_pairs})",
            flush=True,
        )
        print(
            "[DEPLOY] episode timed out before the success rotation threshold",
            file=sys.stderr,
            flush=True,
        )
        return timeout_code

    try:
        health = client.ping()
        effective_execute_steps = int(health.get("execute_steps", -1))
        if effective_execute_steps <= 0:
            raise RuntimeError("inference service returned an invalid execute_steps value")
        print(
            f"[DEPLOY] hover ACT ready: contract={health.get('dataset_contract')} "
            f"checkpoint={health.get('checkpoint')} device={health.get('device')} "
            f"execute_steps={effective_execute_steps} requested_fps={args.fps:.3f} "
            f"arm_speed={args.arm_speed_rad_s:.3f} rad/s "
            f"max_joint_step={args.max_joint_step_rad:.6f} rad "
            f"stable_gate={args.hover_stable_duration_s:.3f} s "
            f"safety_hold/abort={args.safety_hold_duration_s:.2f}/"
            f"{args.safety_abort_duration_s:.2f} s "
            f"success={args.success_rotation_deg:.1f} deg",
            flush=True,
        )

        initial_observation = wait_for_stable_observation()
        if initial_observation is None:
            raise RuntimeError("ROS stopped before a stable hover observation was received")
        client.reset()
        timestamp_ns, latest_state, latest_images = initial_observation
        update_platform_metrics(latest_state)
        first_timestamp_ns = timestamp_ns
        latest_observation_wall_s = time.monotonic()
        print(
            f"[DEPLOY] stable hover gate passed at stamp={timestamp_ns}: "
            f"position_error={np.linalg.norm(latest_state[0:3]):.5f} m "
            f"linear_speed={np.linalg.norm(latest_state[6:9]):.5f} m/s "
            f"angular_speed={np.linalg.norm(latest_state[9:12]):.5f} rad/s",
            flush=True,
        )
        # The first policy observation determines which behaviour mode ACT
        # commits to, so log it in full for comparison against the training
        # first-frame distribution.
        print(
            "[DEPLOY] first observation state="
            + np.array2string(
                np.asarray(latest_state, dtype=np.float64),
                precision=5,
                separator=",",
                max_line_width=400,
                suppress_small=False,
            ),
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
            update_platform_metrics(latest_state)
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
            if baseline_progress_deg is not None and node.progress_deg is not None:
                loosened_deg = loosened_degrees_from_baseline(
                    baseline_progress_deg,
                    node.progress_deg,
                )
                maximum_loosened_deg = max(maximum_loosened_deg, loosened_deg)

            observed_violations = platform_safety_violations(
                latest_state,
                platform_offset_m=platform_position_correction(),
                max_position_error_m=args.safety_position_error_m,
                max_attitude_error=args.safety_attitude_error,
                max_linear_speed_m_s=args.safety_linear_speed_m_s,
                max_angular_speed_rad_s=args.safety_angular_speed_rad_s,
            )
            if observed_violations:
                violation_frames += 1
                if not reported_ignored_violation and args.ignore_platform_safety:
                    reported_ignored_violation = True
                    print(
                        "[DEPLOY] platform safety envelope exceeded but enforcement "
                        "is disabled: " + ", ".join(observed_violations),
                        flush=True,
                    )
            # With enforcement disabled the envelope is measured and reported
            # but never acted on, so the policy keeps running through platform
            # excursions.  Success is likewise no longer gated on the envelope.
            violations = () if args.ignore_platform_safety else observed_violations
            if violations:
                safety_recovery_since_ns = None
                if safety_event_since_ns is None:
                    safety_event_since_ns = timestamp_ns
                    print(
                        "[DEPLOY] platform safety envelope exceeded: "
                        + ", ".join(violations),
                        flush=True,
                    )
                unsafe_duration_s = max(
                    0.0,
                    (timestamp_ns - safety_event_since_ns) * 1.0e-9,
                )
                if unsafe_duration_s >= args.safety_abort_duration_s:
                    pending_actions.clear()
                    publish_current_hold(
                        timestamp_ns,
                        f"platform instability abort after {unsafe_duration_s:.3f} s",
                        safety_hold=True,
                    )
                    print(
                        "[DEPLOY] aborting after sustained platform instability: "
                        f"duration={unsafe_duration_s:.3f} s violations="
                        + ", ".join(violations),
                        file=sys.stderr,
                        flush=True,
                    )
                    return 2
                if unsafe_duration_s >= args.safety_hold_duration_s:
                    if not safety_holding:
                        safety_holding = True
                        pending_actions.clear()
                        print(
                            "[DEPLOY] entering safety hold after sustained instability: "
                            f"duration={unsafe_duration_s:.3f} s",
                            flush=True,
                        )
                    publish_current_hold(
                        timestamp_ns,
                        f"platform instability {unsafe_duration_s:.3f} s",
                        safety_hold=True,
                    )
                    continue
            elif safety_event_since_ns is not None:
                if not safety_holding:
                    print("[DEPLOY] transient platform excursion cleared", flush=True)
                    safety_event_since_ns = None
                else:
                    if safety_recovery_since_ns is None:
                        safety_recovery_since_ns = timestamp_ns
                    recovery_duration_s = max(
                        0.0,
                        (timestamp_ns - safety_recovery_since_ns) * 1.0e-9,
                    )
                    if recovery_duration_s < args.safety_recovery_duration_s:
                        publish_current_hold(
                            timestamp_ns,
                            f"platform recovery {recovery_duration_s:.3f} s",
                            safety_hold=True,
                        )
                        continue
                    print(
                        "[DEPLOY] platform recovered; resetting ACT history and "
                        f"resuming after {recovery_duration_s:.3f} s stable",
                        flush=True,
                    )
                    safety_event_since_ns = None
                    safety_recovery_since_ns = None
                    safety_holding = False
                    pending_actions.clear()
                    client.reset()
            # Safety has precedence over task completion.  In particular, a
            # frame that simultaneously reports 30 degrees of progress and a
            # platform excursion must hold/abort rather than be accepted as a
            # successful deployment.
            if not violations and maximum_loosened_deg >= args.success_rotation_deg:
                pending_actions.clear()
                publish_current_hold(
                    timestamp_ns,
                    f"bulb loosened {maximum_loosened_deg:.3f} deg",
                )
                print(
                    "[DEPLOY] success threshold reached; policy stopped and "
                    f"arm held at measured position: loosened={maximum_loosened_deg:.3f} "
                    f"deg >= {args.success_rotation_deg:.3f} deg, sent={sent}, "
                    f"inferences={inference_count}",
                    flush=True,
                )
                return 0
            timeout_code = check_episode_timeout(timestamp_ns)
            if timeout_code:
                return timeout_code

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
                # Repeat the ordered target sequence to time-dilate the
                # demonstrated reach/close/rotate phases.  This is different
                # from only lowering max_joint_step_rad: target ordering and
                # gripper timing remain aligned with the learned trajectory.
                for predicted_action in predicted:
                    repeat_count = (
                        args.closed_action_repeat
                        if gripper_latched_closed or float(predicted_action[5]) < 0.0
                        else args.action_repeat
                    )
                    for _ in range(repeat_count):
                        pending_actions.append(predicted_action.copy())
                refreshed = drain_latest_observation()
                current_timestamp_ns = timestamp_ns
                if refreshed is not None:
                    current_timestamp_ns = refreshed[0]
                    latest_observation_wall_s = time.monotonic()
                print(
                    f"[DEPLOY] planned {len(predicted)} actions (+repeat={args.action_repeat}, "
                    f"closed_repeat={args.closed_action_repeat}, "
                    f"queued={len(pending_actions)}) in {inference_ms:.1f} ms "
                    f"request_stamp={request_timestamp_ns} current_stamp={current_timestamp_ns}",
                    flush=True,
                )
                if refreshed is not None:
                    # Re-run success and platform-safety checks against the
                    # newest state before consuming any action from this chunk.
                    observation = refreshed
                    continue

            raw_action = pending_actions.popleft()
            clipped_reference = clip_policy_action(raw_action)
            # Rate-limit against the last *published target* whenever one is
            # available.  Limiting only against the latest measured position
            # bounds the command-to-state gap, but still permits a target to
            # reverse by nearly two steps when the measured arm lags behind
            # (a common occurrence at ACT chunk boundaries).  That reversal
            # injects an avoidable acceleration impulse into the free platform.
            # A measured reference is retained for the first command and
            # after a safety hold, when ``last_action`` is reset to a measured
            # joint hold.
            step_reference = (
                latest_state[12:17]
                if last_action is None
                else last_action[:5]
            )
            action = limit_joint_step(
                raw_action,
                step_reference,
                args.max_joint_step_rad,
            )
            # The floor is applied after step limiting on purpose: limiting is
            # relative to measured feedback, so a floor applied before it would
            # be pulled straight back down once the arm is already negative.
            action, floor_engaged = apply_demonstrated_floor(
                action, args.action_floor_rad
            )
            if floor_engaged:
                floor_engagements += 1
                if floor_engagements == 1:
                    print(
                        "[DEPLOY] demonstrated-envelope floor engaged at "
                        f"{args.action_floor_rad:+.4f} rad stamp={timestamp_ns}",
                        flush=True,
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
                    print(
                        f"[DEPLOY] failed to publish arm hold: {error}",
                        file=sys.stderr,
                        flush=True,
                    )
            print_deployment_summary()
            client.close()
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
