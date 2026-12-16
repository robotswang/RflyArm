# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compatibility re-exports for play.py and external Isaac Lab launchers."""

from pathlib import Path
import sys

# Direct script execution puts scripts/rsl_rl, not the repository, on sys.path.
_root = str(Path(__file__).resolve().parents[3])
if _root not in sys.path:
    sys.path.insert(0, _root)

from learning.rl_common.cli_args import add_rsl_rl_args, parse_rsl_rl_cfg, update_rsl_rl_cfg

__all__ = ["add_rsl_rl_args", "parse_rsl_rl_cfg", "update_rsl_rl_cfg"]
