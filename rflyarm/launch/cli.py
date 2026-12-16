"""Dispatch to existing entry points without importing Isaac, ROS or LeRobot."""

import argparse
import os
from pathlib import Path
import subprocess

from rflyarm.core.assets import REPO_ROOT, URDF_PATH, WORLD_DIR
from rflyarm.launch.bootstrap import ROS_PYTHON, ROS_SETUP, isaac_paths


def doctor():
    lab, sim = isaac_paths()
    checks = {
        "Isaac Lab": lab,
        "Isaac Sim ROS": sim,
        "ROS 2 Humble": ROS_SETUP,
        "System Python": ROS_PYTHON,
        "Robot": URDF_PATH,
        "World": WORLD_DIR / "World0.usd",
        "Robot USD": WORLD_DIR / "SubUSDs/rflyarm_flu.usda",
        "Bulb USD": WORLD_DIR / "SubUSDs/target_bulb.usd",
        "LeRobot": os.getenv(
            "RFLYARM_LEROBOT_PYTHON", str(Path.home() / "miniconda3/envs/lerobot/bin/python")
        ),
    }
    missing = 0
    for name, path in checks.items():
        ok = bool(path and Path(path).is_file())
        print(f"[{'OK' if ok else 'MISSING'}] {name}: {path}")
        missing += not ok
    for name, command in (
        ("GPU", ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
        (
            "LeRobot version",
            [
                checks["LeRobot"],
                "-I",
                "-c",
                "from importlib.metadata import version; print(version('lerobot'))",
            ],
        ),
        (
            "Simulator Python",
            [
                str(sim.with_name("python.sh")),
                "-c",
                "import torch, yaml; print('CUDA', torch.version.cuda); "
                "raise SystemExit(0 if torch.cuda.is_available() else 1)",
            ],
        ),
    ):
        try:
            result = subprocess.run(
                command,
                text=True,
                capture_output=True,
                timeout=25,
                env={k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "LD_LIBRARY_PATH"}},
            )
            if result.returncode:
                raise RuntimeError((result.stderr or result.stdout).strip() or "check failed")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"[FAILED] {name}: {exc}")
            missing += 1
        else:
            print(f"[OK] {name}: {result.stdout.strip()}")
    return int(missing > 0)


def parser():
    root = argparse.ArgumentParser(prog="rfly", allow_abbrev=False)
    subs = root.add_subparsers(dest="cmd", required=True)
    sim = subs.add_parser("sim", allow_abbrev=False)
    sim.add_argument("--scenario", choices=["standard", "fixed", "hover"], default="standard")
    sim.add_argument("--config", type=Path)
    task = subs.add_parser("task")
    task.add_argument("name", choices=["remove-bulb"])
    for cmd, actions in [("il", ["collect", "deploy"]), ("rl", ["train", "play"])]:
        sub = subs.add_parser(cmd, allow_abbrev=False)
        sub.add_argument("action", choices=actions)
        sub.add_argument("--mode", choices=["fixed", "hover"], required=True)
    subs.add_parser("agent", add_help=False, help="本地 DeepSeek Flash 实验控制台")
    subs.add_parser("test")
    subs.add_parser("doctor")
    return root


def command(args, rest):
    """Return argv, working directory and environment overlay for one child."""
    env = {}
    cwd = REPO_ROOT
    if args.cmd == "sim":
        if args.config:
            env["RFLYARM_CONFIG"] = str(args.config.resolve(strict=True))
        script = "run_simulation.py"
        if args.scenario == "hover":
            script = "bulb_removal_hover_il/scripts/run_hover_only.py"
        env["RFLYARM_REMOVE_BULB_FIXED_PLATFORM"] = "1" if args.scenario == "fixed" else "0"
    elif args.cmd == "task":
        script = "remove_bulb.py"
    elif args.cmd == "agent":
        script = "rflyarm/agent/__main__.py"
    elif args.cmd == "test":
        return [str(ROS_PYTHON), "-m", "pytest", *rest], cwd, env
    else:
        hover = args.mode == "hover"
        project = "bulb_removal" + ("_hover" if hover else "") + "_" + args.cmd
        if args.cmd == "rl":
            from learning.rl_common.profiles import FIXED, HOVER

            profile = HOVER if hover else FIXED
            if any(arg == "--task" or arg.startswith("--task=") for arg in rest):
                raise ValueError("--mode selects the RL task, omit --task")
            cwd = REPO_ROOT / project
            return (
                [
                    str(isaac_paths()[0]),
                    "-p",
                    f"scripts/rsl_rl/{args.action}.py",
                    "--task",
                    profile.gym_id,
                    *rest,
                ],
                cwd,
                env,
            )
        if args.action == "collect":
            name = f"record_{args.mode}_dataset"
        else:
            name = "run_hover_act_deployment" if hover else "run_act_deployment"
        script = f"{project}/scripts/{name}.py"
        cwd = Path.cwd()
    return [str(ROS_PYTHON), str(REPO_ROOT / script), *rest], cwd, env


def main():
    cli = parser()
    args, rest = cli.parse_known_args()
    if args.cmd == "doctor":
        if rest:
            cli.error(f"unexpected arguments: {rest}")
        return doctor()
    try:
        argv, cwd, env = command(args, rest)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    os.chdir(cwd)
    os.execve(argv[0], argv, {**os.environ, **env})
