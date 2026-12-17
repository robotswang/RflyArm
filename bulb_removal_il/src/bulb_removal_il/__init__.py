"""Self-contained imitation-learning tooling for the RflyArm bulb task."""

# Legacy standalone scripts and Conda subprocesses expose only this
# task's src directory. Locate the shared checkout without relying on cwd.
from pathlib import Path
import sys

_checkout = str(Path(__file__).resolve().parents[3])
if _checkout not in sys.path:
    sys.path.append(_checkout)

from .schema import (
    ACTION_KEY,
    ACTION_NAMES,
    DATASET_FPS,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_KEYS,
    STATE_KEY,
    STATE_NAMES,
    TASK_DESCRIPTION,
)

__all__ = [
    "ACTION_KEY",
    "ACTION_NAMES",
    "DATASET_FPS",
    "HAND_IMAGE_KEY",
    "HEAD_IMAGE_KEY",
    "IMAGE_KEYS",
    "STATE_KEY",
    "STATE_NAMES",
    "TASK_DESCRIPTION",
]
