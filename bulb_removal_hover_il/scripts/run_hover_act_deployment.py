#!/usr/bin/env python3
"""Launch the hover ACT service and ROS 2 control node in terminal 2.

Terminal 1 must already be running ``run_hover_only.py``.  The ACT service is
started in the ``lerobot`` environment, while the ROS node runs with the
system Humble Python, matching the fixed-platform deployment architecture.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shlex
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bulb_removal_hover_il.hover_control import (
    DEFAULT_SAFETY_ABORT_DURATION_S,
    DEFAULT_SAFETY_ANGULAR_SPEED_RAD_S,
    DEFAULT_SAFETY_ATTITUDE_ERROR,
    DEFAULT_SAFETY_HOLD_DURATION_S,
    DEFAULT_SAFETY_LINEAR_SPEED_M_S,
    DEFAULT_SAFETY_POSITION_ERROR_M,
    DEFAULT_SAFETY_RECOVERY_DURATION_S,
    DEFAULT_SUCCESS_ROTATION_DEG,
    HOVER_ARM_COMMAND_SPEED_ENV,
    HOVER_ARM_SPEED_CANDIDATES_RAD_S,
    HOVER_PLATFORM_NOMINAL_POSITION,
    joint_step_for_rate,
    resolve_platform_offset_args,
    resolve_hover_arm_speed_config,
)
from bulb_removal_hover_il.schema import CONTROL_HZ

from learning.il_common.deployment import deployment_environment, prepare_socket_path, run_deployment

ROS_SETUP = Path("/opt/ros/humble/setup.bash")
ROS_PYTHON = Path("/usr/bin/python3")
CONDA_EXE = shutil.which("conda")


def default_socket() -> Path:
    return ROOT / "cache" / "hover_act_v2_deployment.sock"


def build_server_command(args: argparse.Namespace) -> list[str]:
    return [
        str(CONDA_EXE),
        "run",
        "-s",
        "-n",
        args.conda_env,
        "python",
        "-m",
        "bulb_removal_hover_il.inference.server",
        "--checkpoint",
        str(args.checkpoint),
        "--socket",
        str(args.socket),
        "--device",
        args.device,
        "--execute-steps",
        str(args.execute_steps),
    ]


def build_ros_command(args: argparse.Namespace) -> list[str]:
    offset_x, offset_y = resolve_platform_offset_args(args)
    max_joint_step = args.max_joint_step_rad
    if max_joint_step is None:
        max_joint_step = joint_step_for_rate(args.arm_speed_rad_s, args.fps)
    command = [
        str(ROS_PYTHON),
        str(ROOT / "scripts" / "run_hover_act_node.py"),
        "--socket",
        str(args.socket),
        "--fps",
        str(args.fps),
        "--episode-seconds",
        str(args.episode_seconds),
        "--inference-timeout-s",
        str(args.inference_timeout_s),
        "--observation-timeout-s",
        str(args.observation_timeout_s),
        "--arm-speed-rad-s",
        str(args.arm_speed_rad_s),
        "--max-joint-step-rad",
        str(max_joint_step),
        "--action-repeat",
        str(args.action_repeat),
        "--closed-action-repeat",
        str(args.closed_action_repeat),
        "--hover-stable-duration-s",
        str(args.hover_stable_duration_s),
        "--log-every",
        str(args.log_every),
        "--success-rotation-deg",
        str(args.success_rotation_deg),
        "--safety-position-error-m",
        str(args.safety_position_error_m),
        "--safety-attitude-error",
        str(args.safety_attitude_error),
        "--safety-linear-speed-m-s",
        str(args.safety_linear_speed_m_s),
        "--safety-angular-speed-rad-s",
        str(args.safety_angular_speed_rad_s),
        "--safety-hold-duration-s",
        str(args.safety_hold_duration_s),
        "--safety-abort-duration-s",
        str(args.safety_abort_duration_s),
        "--safety-recovery-duration-s",
        str(args.safety_recovery_duration_s),
    ]
    if args.ignore_platform_safety:
        command.append("--ignore-platform-safety")
    if args.action_floor_rad is None:
        command.append("--no-action-floor")
    else:
        command.extend(["--action-floor-rad", str(args.action_floor_rad)])
    if args.start_at_sim_time_s is not None:
        command.extend(["--start-at-sim-time-s", str(args.start_at_sim_time_s)])
    if args.hover_position is not None:
        command.extend(["--hover-position", *(str(value) for value in args.hover_position)])
    command.extend(
        [
            "--platform-offset-x-m",
            str(offset_x),
            "--platform-offset-y-m",
            str(offset_y),
        ]
    )
    shell_command = " && ".join(
        (
            f"source {shlex.quote(str(ROS_SETUP))}",
            f"exec {shlex.join(command)}",
        )
    )
    return ["/usr/bin/bash", "-lc", shell_command]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--socket", type=Path, default=default_socket())
    parser.add_argument("--conda-env", default="lerobot")
    parser.add_argument("--device", default="cuda")
    # The checkpoint predicts 100 steps, but deployment deliberately executes
    # a shorter receding-horizon prefix so fresh state and image feedback can
    # correct phase errors before the next chunk is consumed.
    parser.add_argument("--execute-steps", type=int, default=10)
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
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--episode-seconds", type=float, default=50.0)
    parser.add_argument("--inference-timeout-s", type=float, default=10.0)
    parser.add_argument("--observation-timeout-s", type=float, default=30.0)
    parser.add_argument("--startup-timeout-s", type=float, default=120.0)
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
    parser.add_argument("--hover-stable-duration-s", type=float, default=0.20)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--hover-position",
        type=float,
        nargs=3,
        default=HOVER_PLATFORM_NOMINAL_POSITION,
    )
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
            "measure the platform envelope without enforcing it: no hold, no "
            "ACT history reset, no abort.  Use only to check whether the "
            "policy can complete the task at all."
        ),
    )
    parser.add_argument(
        "--start-at-sim-time-s",
        type=float,
        default=None,
        help=(
            "begin the policy at this simulation timestamp instead of the "
            "stability gate; the v3 recorder always captures from 1.12 s"
        ),
    )
    parser.add_argument(
        "--action-floor-rad",
        type=float,
        default=-0.005,
        help=(
            "lower bound for arm_joint2/3/5/6; the v3 demonstrations never "
            "command these negative, so an unbounded negative excursion is "
            "outside the training distribution"
        ),
    )
    parser.add_argument(
        "--no-action-floor",
        dest="action_floor_rad",
        action="store_const",
        const=None,
        help="disable the demonstrated-envelope floor",
    )
    parser.add_argument("--server-start-timeout-s", type=float, default=120.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not ROS_SETUP.is_file() or not ROS_PYTHON.is_file():
        raise FileNotFoundError("ROS 2 Humble system runtime is unavailable")
    if CONDA_EXE is None:
        raise FileNotFoundError("Conda executable is unavailable on PATH")
    if not math.isfinite(args.fps) or not math.isclose(
        args.fps, CONTROL_HZ, rel_tol=0.0, abs_tol=1.0e-9
    ):
        raise ValueError(
            f"fps is fixed by the hover contract at {CONTROL_HZ} Hz; got {args.fps!r}"
        )
    if (
        not math.isfinite(args.episode_seconds)
        or args.episode_seconds <= 0
        or not math.isfinite(args.hover_stable_duration_s)
        or args.hover_stable_duration_s < 0
    ):
        raise ValueError(
            "episode-seconds must be finite and positive; "
            "hover-stable-duration-s must be finite and non-negative"
        )
    positive_timeouts = (
        args.inference_timeout_s,
        args.observation_timeout_s,
        args.server_start_timeout_s,
    )
    if not all(
        math.isfinite(value) and value > 0.0 for value in positive_timeouts
    ):
        raise ValueError("deployment timeouts must be finite and positive")
    matched_step = joint_step_for_rate(args.arm_speed_rad_s, args.fps)
    if args.max_joint_step_rad is None:
        args.max_joint_step_rad = matched_step
    if (
        not math.isfinite(args.max_joint_step_rad)
        or args.max_joint_step_rad <= 0.0
        or args.max_joint_step_rad > matched_step + 1.0e-12
    ):
        raise ValueError(
            "max-joint-step-rad must be positive and no greater than "
            f"arm-speed-rad-s / fps ({matched_step:.6f} rad)"
        )
    if args.execute_steps < 1:
        raise ValueError("--execute-steps must be at least 1")
    if args.action_repeat < 1:
        raise ValueError("--action-repeat must be at least 1")
    if args.closed_action_repeat is None:
        args.closed_action_repeat = args.action_repeat
    if args.closed_action_repeat < 1:
        raise ValueError("--closed-action-repeat must be at least 1")
    positive_safety_values = (
        args.success_rotation_deg,
        args.safety_position_error_m,
        args.safety_attitude_error,
        args.safety_linear_speed_m_s,
        args.safety_angular_speed_rad_s,
        args.safety_abort_duration_s,
    )
    if not all(
        math.isfinite(value) and value > 0.0
        for value in positive_safety_values
    ):
        raise ValueError("success and safety limits must be finite and positive")
    if (
        not math.isfinite(args.safety_hold_duration_s)
        or not math.isfinite(args.safety_recovery_duration_s)
        or args.safety_hold_duration_s < 0.0
        or args.safety_recovery_duration_s < 0.0
    ):
        raise ValueError("safety hold/recovery durations must be non-negative")
    if args.safety_abort_duration_s < args.safety_hold_duration_s:
        raise ValueError("safety abort duration must be at least the hold duration")
    if args.log_every < 1:
        raise ValueError("log-every must be at least 1")
    if args.hover_position is not None and not all(
        math.isfinite(value) for value in args.hover_position
    ):
        raise ValueError("hover-position must contain three finite values")
    offset_x, offset_y = resolve_platform_offset_args(args)
    args.platform_offset_x_m = offset_x
    args.platform_offset_y_m = offset_y
    socket_path = args.socket.expanduser()
    prepare_socket_path(socket_path)
    args.socket = socket_path
    environment = deployment_environment(ROOT / "src")
    environment[HOVER_ARM_COMMAND_SPEED_ENV] = format(args.arm_speed_rad_s, ".17g")
    print(
        "[DEPLOY] hover ACT automatic preflight; start run_hover_only.py separately",
        flush=True,
    )
    print(
        "[DEPLOY] matched hover arm settings: "
        f"speed={args.arm_speed_rad_s:.3f} rad/s, "
        f"step={args.max_joint_step_rad:.6f} rad at {args.fps:.1f} Hz, "
        f"platform_offset=({offset_x:.4f},{offset_y:.4f}) m, "
        f"execute_steps={args.execute_steps}; use the same --arm-speed-rad-s "
        "for run_hover_only.py",
        flush=True,
    )
    return run_deployment(
        server_command=build_server_command(args),
        ros_command=build_ros_command(args),
        project_root=REPO_ROOT,
        socket_path=socket_path,
        timeout_s=args.server_start_timeout_s,
        environment=environment,
    )


if __name__ == "__main__":
    raise SystemExit(main())
