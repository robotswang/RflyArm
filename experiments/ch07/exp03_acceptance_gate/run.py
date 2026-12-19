"""Chapter 7, experiment 3. Offline, no simulator or ROS processes required."""

import argparse
import csv
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
CHAPTER = HERE.parent
sys.path.insert(0, str(CHAPTER))
from common.report import gate_report

DEFAULT_INPUTS = [
    CHAPTER / "exp01_control_variables/outputs/trials.csv",
    CHAPTER / "exp02_anchor_vs_hover/outputs/trials.csv",
    *sorted(CHAPTER.glob("exp02_anchor_vs_hover/outputs/wind_y_*/trials.csv")),
]


def write_table(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", help="One or more measured trial CSVs")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    args = parser.parse_args()

    import yaml
    from statistics_analysis import analyse, read_trials, teaching_examples
    from plot import draw

    paths = args.input or [path for path in DEFAULT_INPUTS if path.is_file()]
    try:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        groups = read_trials(paths)
        intervals, decisions = analyse(groups, cfg)
        examples, case = teaching_examples(cfg["confidence"])
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        print("Trial data", path)
    if not decisions:
        print("No measured trials. Teaching examples only, no admission decision.")
    for row in decisions:
        print(f"{row['experiment']} / {row['group']}    {row['k']}/{row['n']}    "
              f"CI [{row['lower']:.2%}, {row['upper']:.2%}]    "
              f"{'PASS' if row['passed'] else 'FAIL'}")
    for filename, rows, sample in [
        ("intervals.csv", intervals, examples[0]),
        ("gates.csv", decisions, case),
    ]:
        fields = ["experiment", "group", *(key for key in sample if key != "source")]
        write_table(out / filename, rows, fields)
    write_table(out / "examples.csv", examples, examples[0].keys())
    write_table(out / "counterexample.csv", [case], case.keys())
    draw(examples, decisions, out / "intervals.png")
    gate_report(out, cfg, decisions, case)
    print(f"Teaching counterexample    score {case['score']:.1f}/100    "
          f"unsafe rate {case['unsafe_rate']:.0%} > {case['max_unsafe_rate']:.0%}    FAIL")
    print("Results", out)


if __name__ == "__main__":
    sys.path.insert(0, str(CHAPTER.parents[1]))
    from rflyarm.launch.bootstrap import isaac_environment, isaac_paths, launch_process

    # Reuse the project's Python if available, without loading the ROS bridge.
    python, _ = isaac_paths()
    if python.is_file() and Path(sys.executable).resolve() != python.resolve():
        argv = [str(python), str(HERE / "run.py"), *sys.argv[1:]]
        raise SystemExit(launch_process(argv, isaac_environment(ros=False)))
    main()
