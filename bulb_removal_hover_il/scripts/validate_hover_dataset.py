#!/usr/bin/env python3
"""Validate a finalized local hover LeRobot v3 collection."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bulb_removal_hover_il.schema import DEFAULT_DATASET_NAME  # noqa: E402

_cache = ROOT / "cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(_cache))
os.environ.setdefault("HF_DATASETS_CACHE", str(_cache / "datasets"))
os.environ.setdefault("HF_HUB_CACHE", str(_cache / "hub"))

from bulb_removal_hover_il.dataset.validate import (  # noqa: E402
    DEFAULT_MAX_P99_ANGULAR_SPEED_RAD_S,
    DEFAULT_MAX_P99_LINEAR_SPEED_M_S,
    DEFAULT_MAX_P99_POSITION_ERROR_M,
    validate_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    default_root = ROOT / "data" / "lerobot" / DEFAULT_DATASET_NAME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument(
        "--repo-id",
        help="LeRobot repository id; defaults to local/<dataset root name>",
    )
    parser.add_argument(
        "--expected-episodes",
        type=int,
        default=50,
        help="required finalized episode count (use the pilot total when validating a pilot)",
    )
    parser.add_argument("--min-duration-s", type=float, default=1.0)
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=40.0,
        help="strict upper bound on first-to-last-sample episode duration",
    )
    parser.add_argument(
        "--image-samples-per-episode",
        type=int,
        default=1,
        help="representative frames decoded from every episode; 0 skips video decoding",
    )
    parser.add_argument(
        "--no-decode-sample",
        action="store_true",
        help="compatibility alias for --image-samples-per-episode 0",
    )
    parser.add_argument(
        "--max-p99-position-error-m",
        type=float,
        default=DEFAULT_MAX_P99_POSITION_ERROR_M,
    )
    parser.add_argument(
        "--max-p99-linear-speed-m-s",
        type=float,
        default=DEFAULT_MAX_P99_LINEAR_SPEED_M_S,
    )
    parser.add_argument(
        "--max-p99-angular-speed-rad-s",
        type=float,
        default=DEFAULT_MAX_P99_ANGULAR_SPEED_RAD_S,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="collection manifest path; defaults to <root>/collection_manifest.json",
    )
    parser.add_argument(
        "--require-manifest",
        action="store_true",
        help="fail if the optional collection manifest is absent",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.expected_episodes <= 0:
        parser.error("--expected-episodes must be positive")
    if args.min_duration_s < 0.0:
        parser.error("--min-duration-s cannot be negative")
    if args.max_duration_s <= args.min_duration_s:
        parser.error("--max-duration-s must exceed --min-duration-s")
    if args.image_samples_per_episode < 0:
        parser.error("--image-samples-per-episode cannot be negative")
    for option, value in (
        ("--max-p99-position-error-m", args.max_p99_position_error_m),
        ("--max-p99-linear-speed-m-s", args.max_p99_linear_speed_m_s),
        ("--max-p99-angular-speed-rad-s", args.max_p99_angular_speed_rad_s),
    ):
        if value <= 0.0:
            parser.error(f"{option} must be positive")

    root = args.root.resolve()
    repo_id = args.repo_id or f"local/{root.name}"
    report = validate_dataset(
        root=root,
        repo_id=repo_id,
        expected_episodes=args.expected_episodes,
        minimum_duration_s=args.min_duration_s,
        maximum_duration_s=args.max_duration_s,
        maximum_p99_position_error_m=args.max_p99_position_error_m,
        maximum_p99_linear_speed_m_s=args.max_p99_linear_speed_m_s,
        maximum_p99_angular_speed_rad_s=args.max_p99_angular_speed_rad_s,
        image_samples_per_episode=args.image_samples_per_episode,
        decode_sample=False if args.no_decode_sample else None,
        manifest_path=args.manifest,
        require_manifest=args.require_manifest,
    )
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
