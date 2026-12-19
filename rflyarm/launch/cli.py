"""Start the simulator, scripted task or ROS tools without importing Kit."""

import argparse
import os
from pathlib import Path
import subprocess

from rflyarm.core.assets import REPO_ROOT, URDF_PATH, WORLD_DIR
from rflyarm.launch.bootstrap import (
    ROS_PYTHON, ROS_SETUP, WINDOWS, isaac_environment, isaac_paths, launch_process,
)
from rflyarm.launch.process import SIMULATION_LAUNCHER


def doctor():
    lab, sim = isaac_paths()
    checks = {
        "Isaac Lab Python": lab,
        "Isaac Lab version": lab.parents[2] / "VERSION",
        "Robot": URDF_PATH,
        "World": WORLD_DIR / "World0.usd",
        "Robot USD": WORLD_DIR / "SubUSDs/rflyarm_flu.usda",
        "Bulb USD": WORLD_DIR / "SubUSDs/target_bulb.usd",
    }
    if WINDOWS:
        checks["ROS 2 Jazzy"] = sim / "exts/isaacsim.ros2.core/jazzy/lib/rcl.dll"
    else:
        checks.update({
            "Isaac Sim ROS": sim / "exts/isaacsim.ros2.core/humble/lib/librcl.so",
            "ROS 2 Humble": ROS_SETUP,
            "System Python": ROS_PYTHON,
        })
    missing = 0
    for name, path in checks.items():
        ok = bool(path and Path(path).is_file())
        if ok and name == "Isaac Lab version":
            installed = path.read_text().strip()
            ok = installed == "3.1.0"
            path = f"{installed} (expected 3.1.0)"
        print(f"[{'OK' if ok else 'MISSING'}] {name}: {path}")
        missing += not ok
    commands = [
        ("GPU", ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
        (
            "Simulator Python",
            [
                str(lab),
                "-I",
                "-c",
                "from importlib.metadata import version; import torch, yaml, isaaclab, numba, numpy; "
                "sim = version('isaacsim'); print('Isaac Sim', sim, 'NumPy', numpy.__version__, "
                "'Numba', numba.__version__, 'CUDA', torch.version.cuda); "
                "raise SystemExit(0 if torch.cuda.is_available() and sim == '6.2.0.0' else 1)",
            ],
        ),
    ]
    if WINDOWS:
        commands.append(("ROS 2 Python", [str(lab), "-m", "rflyarm.launch.windows_ros", "check"]))
    for name, command in commands:
        try:
            result = subprocess.run(
                command,
                text=True,
                errors="replace",
                capture_output=True,
                timeout=60 if WINDOWS else 25,
                cwd=REPO_ROOT,
                env=(
                    isaac_environment(ros=True) if name == "ROS 2 Python"
                    else {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "LD_LIBRARY_PATH"}}
                ),
            )
            if result.returncode:
                raise RuntimeError((result.stderr or result.stdout).strip() or "check failed")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"[FAILED] {name}: {exc}")
            missing += 1
        else:
            print(f"[OK] {name}: {result.stdout.strip()}")
    return int(missing > 0)


ROS_TOOLS = ("test", "probe", "check-flight")


def parser():
    root = argparse.ArgumentParser(prog="python run.py", allow_abbrev=False)
    subs = root.add_subparsers(dest="cmd", required=True)
    sim = subs.add_parser(
        "sim", allow_abbrev=False, help="Start a simulation",
        epilog="All scenarios accept --viz kit|none and --no-ros. "
               "Standard and fixed also accept --no-cameras and --no-lidar.",
    )
    sim.add_argument("--scenario", choices=["standard", "fixed", "hover"], default="standard")
    sim.add_argument("--config", type=Path)
    task = subs.add_parser("task", help="Start a scripted simulation")
    task.add_argument("name", choices=["remove-bulb"])
    task.add_argument("--viz", choices=["kit", "none"])
    if WINDOWS:
        subs.add_parser("check-flight", help="Test flight with a local simulator")
        subs.add_parser("probe", add_help=False, help="Inspect a running ROS 2 graph")
    subs.add_parser("test", add_help=False, help="Run pytest in the ROS environment")
    subs.add_parser("doctor", help="Check assets, CUDA, Isaac Lab and ROS 2")
    return root


def command(args, rest):
    """Select a child and its environment without starting any processes."""
    python = str(isaac_paths()[0] if WINDOWS else ROS_PYTHON)
    env = {}
    if args.cmd == "sim":
        if args.config:
            env["RFLYARM_CONFIG"] = str(args.config.resolve(strict=True))
        script = SIMULATION_LAUNCHER
        if args.scenario == "hover":
            script = REPO_ROOT / "simulation/hover/launcher.py"
        env["RFLYARM_REMOVE_BULB_FIXED_PLATFORM"] = "1" if args.scenario == "fixed" else "0"
    elif args.cmd == "task":
        script = REPO_ROOT / "tasks/bulb_removal/remove_bulb.py"
        if args.viz:
            env["RFLYARM_VIZ"] = args.viz
    elif WINDOWS and args.cmd in ROS_TOOLS:
        return [python, "-m", "rflyarm.launch.windows_ros", args.cmd, *rest], REPO_ROOT, env
    elif args.cmd == "test":
        return [python, "-m", "pytest", *rest], REPO_ROOT, env
    else:
        raise ValueError(f"Unknown command: {args.cmd}")
    return [python, str(script), *rest], REPO_ROOT, env


def main():
    cli = parser()
    args, rest = cli.parse_known_args()
    if args.cmd == "doctor":
        if rest:
            cli.error(f"unexpected arguments: {rest}")
        return doctor()
    if args.cmd == "check-flight" and rest:
        cli.error(f"unexpected arguments: {rest}")
    try:
        argv, cwd, env = command(args, rest)
        base = isaac_environment(ros=True) if WINDOWS and args.cmd in ROS_TOOLS else os.environ
        os.chdir(cwd)
        return launch_process(argv, {**base, **env})
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
