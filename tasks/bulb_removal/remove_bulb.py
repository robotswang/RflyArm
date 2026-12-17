#!/usr/bin/env python3
"""Run the flight ceiling-bulb removal demonstration.

With no arguments, the script runs the complete takeoff, ceiling-contact,
removal, unlock and landing sequence.  ``--fixed`` starts the simulator with
the platform already fixed at the ceiling and sends no control commands.
``--fixed-remove`` starts from the same fixed platform pose and performs the
prescribed Cartesian removal sequence, then stops issuing commands without
waiting for the physical bulb state or unlocking the platform.  ``--fixed-remove-once``
follows the same initial fixed-platform path but stops after the first
rotation.  After every mode, the client remains attached to the running
simulator without issuing commands.
"""

from __future__ import annotations

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rflyarm.launch.bootstrap import bootstrap_ros


def main() -> int:
    bootstrap_ros(__file__, "RFLYARM_REMOVE_BULB_ROS_BOOTSTRAPPED", sys.argv[1:])
    from tasks.bulb_removal.demo import main as run_demo

    return run_demo()


if __name__ == "__main__":
    raise SystemExit(main())
