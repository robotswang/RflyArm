#!/usr/bin/env python3
"""Start the free-hover simulator without running a demonstration."""

from __future__ import annotations

import json
import os
from pathlib import Path


os.environ["RFLYARM_INITIAL_AIRBORNE_POSE"] = json.dumps(
    {
        "position": {"x": 0.06, "y": -0.2, "z": 7.701665},
        "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
    },
    separators=(",", ":"),
)

launcher = Path(__file__).with_name("run_hover_simulation.py")
os.execv("/usr/bin/python3", ["/usr/bin/python3", str(launcher)])
