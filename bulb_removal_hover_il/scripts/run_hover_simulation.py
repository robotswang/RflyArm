#!/usr/bin/env python3
"""Launch the airborne hover-removal simulation.

This launcher mirrors the repository-level ``run_simulation.py`` entrypoint,
but imports the hover IL runtime from this package after Isaac Sim has started.
The separate import path keeps the fixed-platform runtime used by the original
IL data-collection workflow independent from the airborne hover workflow.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOVER_SOURCE_ROOT = PROJECT_ROOT / "bulb_removal_hover_il" / "src"
VIZ_ENV = "RFLYARM_IL_VIZ"
VIZ_CHOICES = ("kit", "none")

# The script is invoked by absolute path from the hover-removal client.  Add
# both the shared simulation package and the local hover package explicitly.
for import_root in (PROJECT_ROOT, HOVER_SOURCE_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from rflyarm.launch.bootstrap import ISAAC_MARKER, bootstrap_isaac
from rflyarm.launch.isaac import run_kit
from simulation.config import DEVICE
from bulb_removal_hover_il.hover_control import (
    HOVER_ARM_SPEED_CANDIDATES_RAD_S,
    export_hover_arm_speed_config,
    resolve_hover_arm_speed_config,
)


def _resolve_visualizer() -> list[str]:
    """Resolve the requested visualizer, preserving inherited collection mode."""

    requested = os.environ.get(VIZ_ENV, "kit").strip().lower()
    if requested not in VIZ_CHOICES:
        raise RuntimeError(f"invalid {VIZ_ENV}={requested!r}; expected one of {', '.join(VIZ_CHOICES)}")
    return [requested]


def _configure_visualizer_from_cli(argv: list[str]) -> str:
    """Resolve public hover options before Isaac Lab bootstraps."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viz",
        choices=VIZ_CHOICES,
        default=_resolve_visualizer()[0],
    )
    parser.add_argument(
        "--arm-speed-rad-s",
        type=float,
        choices=HOVER_ARM_SPEED_CANDIDATES_RAD_S,
        default=None,
        help="hover-only arm command cap; approved pilot candidates only",
    )
    parser.add_argument(
        "--arm-physics-speed-rad-s",
        type=float,
        default=None,
        help="optional hover-only PhysX arm ceiling (default: 1.2x command cap)",
    )
    args = parser.parse_args(argv)
    mode = str(args.viz)
    speed_config = resolve_hover_arm_speed_config(
        command_speed_rad_s=args.arm_speed_rad_s,
        physics_speed_rad_s=args.arm_physics_speed_rad_s,
    )
    os.environ[VIZ_ENV] = mode
    export_hover_arm_speed_config(speed_config)
    return mode


def _run_runtime(simulation_app):
    from bulb_removal_hover_il.hover_runtime import main as run_runtime

    run_runtime(simulation_app)


def main():
    if os.environ.get(ISAAC_MARKER) != "1":
        _configure_visualizer_from_cli(sys.argv[1:])
    bootstrap_isaac(__file__)
    run_kit(_run_runtime, visualizer=_resolve_visualizer(), device=DEVICE, enable_cameras=True)


if __name__ == "__main__":
    main()
