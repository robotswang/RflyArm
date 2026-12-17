# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train this RFlyArm task using the shared RSL-RL runner."""

from pathlib import Path
import sys

# Direct script execution puts scripts/rsl_rl, not the repository, on sys.path.
_root = str(Path(__file__).resolve().parents[3])
if _root not in sys.path:
    sys.path.insert(0, _root)

from learning.rl_common.profiles import HOVER
from learning.rl_common.train import run


if __name__ == "__main__":
    run(HOVER)
