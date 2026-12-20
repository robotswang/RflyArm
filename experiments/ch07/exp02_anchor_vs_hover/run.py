"""Experiment 7.2: run paired, single-twist trials via the public ROS 2 interface."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.report import mode_report
from common.ros_session import Session, add_session_arguments, bootstrap

if __name__ == "__main__":
    bootstrap(__file__)

import yaml

from policy import paired_offset, trial


def save_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_session_arguments(parser)
    parser.add_argument("--trials", type=int, help="Number of paired seeds")
    parser.add_argument("--seed", type=int, help="First seed")
    parser.add_argument("--wind-y", type=float, default=0.0,
                        help="Optional shared map Y wind in m/s, reported separately")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    if args.trials is not None:
        cfg["trials"] = args.trials
    if args.seed is not None:
        cfg["first_seed"] = args.seed
    first, n = cfg["first_seed"], cfg["trials"]
    if n < 1 or first < 0 or first + n > 2**32:
        parser.error("Require at least one pair of valid uint32 seeds")
    if type(cfg["sample_steps"]) is not int or not 1 <= cfg["sample_steps"] <= 250:
        parser.error("sample_steps must be an integer in 1..250")
    if not all(math.isfinite(x) and x > 0 for x in (
        cfg["deadline_s"], cfg["force_limit_n"], cfg["success_deg"], *cfg["duration_s"].values()
    )):
        parser.error("Limits and durations must be finite and positive")
    if not math.isfinite(args.wind_y) or abs(args.wind_y) > 10:
        parser.error("Choose a finite wind speed within ±10 m/s")
    cfg["wind_y_mps"] = args.wind_y
    out = HERE / "outputs"
    if args.wind_y:
        out = out / f"wind_y_{args.wind_y:g}"
    out.mkdir(parents=True, exist_ok=True)
    results, paths, loads = [], [], []
    with Session(attach=args.attach, headless=args.headless,
                 arm_position=cfg["initial_position_m"]) as sim:
        for i in range(n):
            seed = first + i
            offset = paired_offset(cfg, seed)
            # Alternate order to avoid always testing one condition first.
            for group in (("anchor", "hover") if i % 2 == 0 else ("hover", "anchor")):
                print(f"[7.2] Pair {i + 1}/{n}   {group}   seed={seed}", flush=True)
                result, trajectory, forces = trial(sim, cfg, group, seed, offset)
                results.append(result)
                paths.extend(trajectory)
                loads.extend(forces)
                print(f"  twist={result['rotation_deg']:.2f} deg   "
                      f"peak={result['peak_contact_n']:.2f} N   "
                      f"drift={result['peak_drift_mm']:.2f} mm   "
                      f"success={result['success']}", flush=True)

    # A communication error must not replace the previous data with a partial pair.
    save_csv(out / "trajectory.csv", paths)
    save_csv(out / "contact.csv", loads)
    save_csv(out / "trials.csv", results)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    rates = {}
    for group in ("anchor", "hover"):
        count = sum(row["success"] for row in results if row["group"] == group)
        rates[group] = count / n
        print(f"{group}: {count}/{n} ({rates[group]:.1%})")
    print(f"Anchor minus hover: {100 * (rates['anchor'] - rates['hover']):+.1f} percentage points")
    from plot import render
    render(out)
    mode_report(out, cfg, results)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
