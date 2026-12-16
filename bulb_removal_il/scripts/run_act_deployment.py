#!/usr/bin/env python3
"""Run the ACT server and preflight-checked ROS control node in one terminal.

Start ``python run.py task remove-bulb --fixed`` in terminal 1.  This launcher is terminal 2:
it starts the Python 3.12 ACT service through Conda, waits for its Unix socket,
then starts the Python 3.10 ROS Humble client.  Checks pass before control starts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.il_common.deployment import deployment_environment, prepare_socket_path, run_deployment

ROS_SETUP = Path("/opt/ros/humble/setup.bash")
ROS_PYTHON = Path("/usr/bin/python3")
# Resolved from PATH so the launcher does not depend on one user's home
# directory; ``record_fixed_dataset.py`` locates Conda the same way.
CONDA_EXE = shutil.which("conda")


def default_socket() -> Path:
    return ROOT / "cache" / "act_deployment.sock"


def build_server_command(args: argparse.Namespace) -> list[str]:
    return [
        str(CONDA_EXE),
        "run",
        "-s",
        "-n",
        args.conda_env,
        "python",
        "-m",
        "bulb_removal_il.inference.server",
        "--checkpoint",
        str(args.checkpoint),
        "--socket",
        str(args.socket),
        "--device",
        args.device,
        "--execute-steps",
        str(args.execute_steps),
    ]


def resolve_execute_steps(checkpoint: Path) -> int:
    """Read ``n_action_steps`` from a checkpoint's policy config."""

    config_path = Path(checkpoint).expanduser() / "pretrained_model" / "config.json"
    if not config_path.is_file():
        config_path = Path(checkpoint).expanduser() / "config.json"
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    steps = config.get("n_action_steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError(f"{config_path} has no usable n_action_steps: {steps!r}")
    return steps


def build_ros_command(args: argparse.Namespace) -> list[str]:
    command = [
        str(ROS_PYTHON),
        str(ROOT / "scripts" / "act_control_node.py"),
        "--socket",
        str(args.socket),
        "--fps",
        str(args.fps),
        "--episode-seconds",
        str(args.episode_seconds),
        "--stop-after-rotation-deg",
        str(args.stop_after_rotation_deg),
        "--inference-timeout-s",
        str(args.inference_timeout_s),
        "--observation-timeout-s",
        str(args.observation_timeout_s),
        "--max-joint-step-rad",
        str(args.max_joint_step_rad),
        "--log-every",
        str(args.log_every),
    ]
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
    # Default to the checkpoint's own n_action_steps.  A smaller value truncates
    # every predicted chunk, which can strand the policy in a dwell whose
    # "move on" intent lives in the discarded tail.
    parser.add_argument("--execute-steps", type=int, default=None)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--episode-seconds", type=float, default=20.0)
    parser.add_argument("--stop-after-rotation-deg", type=float, default=30.0)
    parser.add_argument("--inference-timeout-s", type=float, default=10.0)
    parser.add_argument("--observation-timeout-s", type=float, default=30.0)
    parser.add_argument("--startup-timeout-s", type=float, default=120.0)
    parser.add_argument("--max-joint-step-rad", type=float, default=0.02)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--server-start-timeout-s", type=float, default=120.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not ROS_SETUP.is_file() or not ROS_PYTHON.is_file():
        raise FileNotFoundError("ROS 2 Humble system runtime is unavailable")
    if CONDA_EXE is None:
        raise FileNotFoundError("Conda executable is unavailable on PATH")
    socket_path = args.socket.expanduser()
    prepare_socket_path(socket_path)
    args.socket = socket_path
    if args.execute_steps is None:
        args.execute_steps = resolve_execute_steps(args.checkpoint)
        print(
            f"[LAUNCH] execute-steps={args.execute_steps} "
            "(from the checkpoint's n_action_steps)",
            flush=True,
        )
    if args.execute_steps < 1:
        raise ValueError("--execute-steps must be at least 1")

    environment = deployment_environment(ROOT / "src")
    print(
        "[DEPLOY] automatic preflight then control; "
        "start python run.py task remove-bulb --fixed separately",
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
