"""Load both local IL packages before pytest collects their sibling tests."""

from importlib import import_module
from pathlib import Path
import sys

# With importlib collection, pytest 9 may create a namespace package from
# <task>/tests first, masking the actual package in <task>/src.
ROOT = Path(__file__).resolve().parent
for task in ("bulb_removal_il", "bulb_removal_hover_il"):
    sys.path.insert(0, str(ROOT / task / "src"))
    import_module(task)
