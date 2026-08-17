#!/usr/bin/env python3
"""Reopen and validate a finalized measured-state LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import os

_cache = ROOT / "cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(_cache))
os.environ.setdefault("HF_DATASETS_CACHE", str(_cache / "datasets"))
os.environ.setdefault("HF_HUB_CACHE", str(_cache / "hub"))

from bulb_removal_il.dataset.validate import validate_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the local RflyArm measured-state LeRobot v3 dataset."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--no-decode-sample", action="store_true")
    args = parser.parse_args(argv)
    report = validate_dataset(
        root=args.root,
        repo_id=args.repo_id,
        decode_sample=not args.no_decode_sample,
    )
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
