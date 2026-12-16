# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Register the RFlyArm Gym extension, including editable installs outside the checkout."""

from pathlib import Path as _Path
import sys as _sys

# Isaac Lab installs this extension independently. Locate its shared Python
# packages before registration without relying on the current working directory.
for _parent in _Path(__file__).resolve().parents:
    if (_parent / "learning/rl_common").is_dir():
        if str(_parent) not in _sys.path:
            _sys.path.insert(0, str(_parent))
        break

# Register Gym environments.
from .tasks import *  # noqa: F403

# NOTE: The UI extension (``ui_extension_example.py``) imports ``omni.ext``, which only exists
# while Kit is running. Kit loads it via the ``...ui_extension_example`` ``[[python.module]]``
# entry in ``config/extension.toml``; it is intentionally not imported here so that importing
# this package stays omni-free for headless use (e.g. Gym registration before SimulationApp).
