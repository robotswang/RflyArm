"""Start the simulator, scripted task or ROS tools without importing Kit."""

import argparse
import os
from pathlib import Path
import subprocess

from rflyarm.core.assets import REPO_ROOT, URDF_PATH, WORLD_DIR
from rflyarm.launch.bootstrap import (
    WINDOWS, isaac_environment, isaac_paths, launch_process,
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
    commands.append(("ROS 2 Python", [str(lab), "-m", "rflyarm.launch.ros_tools", "check"]))
    for name, command in commands:
        try:
            result = subprocess.run(
                command,
                text=True,
                errors="replace",
                capture_output=True,
                timeout=60,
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
    subs.add_parser("check-flight", help="Test flight with a local simulator")
    subs.add_parser("probe", add_help=False, help="Inspect a running ROS 2 graph")
    exp = subs.add_parser("experiment", allow_abbrev=False, help="Run one chapter experiment")
    exp.add_argument("--list", action="store_true", dest="list_experiments")
    exp.add_argument("chapter", nargs="?", help="e.g. ch06")
    exp.add_argument("experiment", nargs="?", help="e.g. exp02")
    subs.add_parser("test", add_help=False, help="Run pytest with the bundled ROS runtime")
    subs.add_parser("doctor", help="Check assets, CUDA, Isaac Lab and ROS 2")
    return root


def experiment_scripts():
    """Resolve only tracked-style chapter entry points below experiments/."""
    scripts = {}
    for script in sorted((REPO_ROOT / "experiments").glob("ch[0-9][0-9]/exp[0-9][0-9]_*/run.py")):
        key = (script.parent.parent.name, script.parent.name.split("_", 1)[0])
        if key in scripts:
            raise ValueError(f"Duplicate experiment: {key}")
        scripts[key] = script
    return scripts


def command(args, rest):
    """Select a child and its environment without starting any processes."""
    python = str(isaac_paths()[0])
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
    elif args.cmd in ROS_TOOLS:
        return [python, "-m", "rflyarm.launch.ros_tools", args.cmd, *rest], REPO_ROOT, env
    elif args.cmd == "experiment":
        key = (args.chapter, args.experiment)
        script = experiment_scripts().get(key)
        if script is None:
            raise ValueError("Select an experiment from 'experiment --list'")
        if not Path(python).is_file():
            raise FileNotFoundError(f"Missing Isaac Lab Python: {python}. Check ISAACLAB_PATH.")
    else:
        raise ValueError(f"Unknown command: {args.cmd}")
    return [python, str(script), *rest], REPO_ROOT, env


def main():
    cli = parser()
    args, rest = cli.parse_known_args()
    if args.cmd == "experiment" and args.list_experiments:
        if args.chapter or args.experiment or rest:
            cli.error("Use --list without an experiment or extra arguments")
        for (chapter, exp), script in experiment_scripts().items():
            print(chapter, exp, script.relative_to(REPO_ROOT).as_posix())
        return 0
    if args.cmd == "doctor":
        if rest:
            cli.error(f"unexpected arguments: {rest}")
        return doctor()
    if args.cmd == "check-flight" and rest:
        cli.error(f"unexpected arguments: {rest}")
    try:
        argv, cwd, env = command(args, rest)
        if args.cmd in ROS_TOOLS:
            base = isaac_environment(ros=True)
        elif args.cmd == "experiment":
            base = isaac_environment()
        else:
            base = os.environ
        os.chdir(cwd)
        return launch_process(argv, {**base, **env})
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
