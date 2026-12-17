"""Make the local IL source and existing simulation helpers importable in tests."""

from __future__ import annotations

import sys
from pathlib import Path

IL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = IL_ROOT.parent
for path in (IL_ROOT / "src", PROJECT_ROOT):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)
