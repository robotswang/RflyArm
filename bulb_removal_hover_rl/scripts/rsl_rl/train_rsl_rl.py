# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compatibility entry point for the original Isaac Lab training launcher."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from learning.rl_common.profiles import HOVER
from learning.rl_common.train import run as train


def run(argv: list[str]) -> None:
    train(HOVER, argv)


if __name__ == "__main__":
    run(sys.argv[1:])
