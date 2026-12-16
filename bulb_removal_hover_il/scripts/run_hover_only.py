#!/usr/bin/env python3
"""Start the free-hover simulator without running a demonstration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bulb_removal_hover_il.hover_control import (
    HOVER_ARM_SPEED_CANDIDATES_RAD_S,
    export_hover_arm_speed_config,
    hover_position_with_platform_offset,
    resolve_hover_arm_speed_config,
    resolve_platform_offset_args as resolve_platform_offset,
)


VIZ_ENV = "RFLYARM_IL_VIZ"
VIZ_CHOICES = ("kit", "none")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--viz",
        choices=VIZ_CHOICES,
        default=os.environ.get(VIZ_ENV, "kit").strip().lower(),
    )
    parser.add_argument(
        "--arm-speed-rad-s",
        type=float,
        choices=HOVER_ARM_SPEED_CANDIDATES_RAD_S,
        default=None,
        help="hover arm command cap shared with collection and deployment",
    )
    parser.add_argument(
        "--arm-physics-speed-rad-s",
        type=float,
        default=None,
        help="optional PhysX arm ceiling (default: 1.2x command cap)",
    )
    parser.add_argument(
        "--platform-offset-m",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        default=None,
        help="initial airborne platform XY offset in metres",
    )
    parser.add_argument(
        "--platform-offset-x-m",
        type=float,
        default=None,
        help="initial airborne platform X offset in metres",
    )
    parser.add_argument(
        "--platform-offset-y-m",
        type=float,
        default=None,
        help="initial airborne platform Y offset in metres",
    )
    return parser


def initial_airborne_pose(offset_x_m: float, offset_y_m: float) -> str:
    """Serialize the pose consumed by the Isaac hover runtime."""

    x, y, z = hover_position_with_platform_offset(offset_x_m, offset_y_m)
    return json.dumps(
        {
            "position": {"x": x, "y": y, "z": z},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
        separators=(",", ":"),
    )


launcher = Path(__file__).with_name("run_hover_simulation.py")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        speed_config = resolve_hover_arm_speed_config(
            command_speed_rad_s=args.arm_speed_rad_s,
            physics_speed_rad_s=args.arm_physics_speed_rad_s,
        )
        offset_x, offset_y = resolve_platform_offset(args)
    except ValueError as error:
        parser.error(str(error))

    export_hover_arm_speed_config(speed_config)
    os.environ[VIZ_ENV] = args.viz
    # Keep the offset visible to child diagnostics; the pose JSON is the
    # authoritative input consumed by the airborne hover runtime.
    os.environ["RFLYARM_IL_PLATFORM_DX_M"] = format(offset_x, ".17g")
    os.environ["RFLYARM_IL_PLATFORM_DY_M"] = format(offset_y, ".17g")
    os.environ["RFLYARM_INITIAL_AIRBORNE_POSE"] = initial_airborne_pose(
        offset_x, offset_y
    )
    print(
        "[Rflyarm] hover-only initial platform offset: "
        f"dx={offset_x:.6f} m dy={offset_y:.6f} m",
        flush=True,
    )
    os.execv("/usr/bin/python3", ["/usr/bin/python3", str(launcher)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
