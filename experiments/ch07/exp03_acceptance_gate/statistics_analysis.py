"""Exact binomial intervals and independent gates on homogeneous trial groups."""

import csv
from collections import defaultdict
import math

from scipy.stats import beta


FIELDS = {"experiment", "group", "seed", "success", "unsafe", "peak_contact_n",
          "deadline_missed", "duration_s"}


def interval(k, n, confidence=0.95):
    """Two-sided Clopper-Pearson interval, including empty tails at k=0 and k=n."""
    if not (type(n) is int and type(k) is int and n > 0 and 0 <= k <= n and 0 < confidence < 1):
        raise ValueError("expected integers 0 <= k <= n, n > 0 and 0 < confidence < 1")
    tail = (1 - confidence) / 2
    low = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    high = 1.0 if k == n else float(beta.isf(tail, k + 1, n - k))
    return dict(n=n, k=k, success_rate=k / n, confidence=confidence,
                lower=low, upper=high, width=high - low)


def evaluate(summary, unsafe_count, peak_contact_n, misses, gates):
    """The composite score is descriptive and never overrides a failed gate."""
    unsafe_rate = unsafe_count / summary["n"]
    miss_rate = misses / summary["n"]
    checks = {
        "success_ok": summary["lower"] >= gates["min_success_lower"],
        "safety_ok": unsafe_rate <= gates["max_unsafe_rate"],
        "force_ok": peak_contact_n <= gates["max_contact_n"],
        "timing_ok": miss_rate <= gates["max_deadline_miss_rate"],
    }
    score = 100 * (0.9 * summary["success_rate"] + 0.1 * (1 - unsafe_rate))
    return dict(**summary, unsafe_count=unsafe_count, unsafe_rate=unsafe_rate,
                peak_contact_n=peak_contact_n, deadline_misses=misses,
                deadline_miss_rate=miss_rate, score=score, **gates, **checks,
                passed=all(checks.values()))


def read_trials(paths):
    groups = defaultdict(list)
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            missing = FIELDS.difference(rows.fieldnames or [])
            if missing:
                raise ValueError(f"{path} missing columns {sorted(missing)}")
            for row in rows:
                try:
                    exp, group = row["experiment"].strip(), row["group"].strip()
                    key = exp, group, int(row["seed"])
                    if not exp or not group or key in seen:
                        raise ValueError(f"empty group or duplicate trial {key}")
                    seen.add(key)
                    for name in ("success", "unsafe", "deadline_missed"):
                        row[name] = int(row[name])
                        if row[name] not in (0, 1):
                            raise ValueError(f"{name} must be 0 or 1")
                    for name in ("duration_s", "peak_contact_n"):
                        row[name] = float(row[name])
                        if not math.isfinite(row[name]) or row[name] < 0:
                            raise ValueError(f"invalid {name}")
                except (ValueError, TypeError, AttributeError) as exc:
                    raise ValueError(f"{path} line {rows.line_num}: {exc}") from exc
                groups[exp, group].append(row)
    return groups


def analyse(groups, cfg):
    """Use file-order prefixes within each group and gate the full batch only."""
    sizes = set(cfg["sample_sizes"])
    if any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("sample_sizes must contain positive integers")
    gates = cfg["gates"]
    for name in ("min_success_lower", "max_unsafe_rate", "max_contact_n", "max_deadline_miss_rate"):
        value = gates[name]
        if (type(value) not in (float, int) or not math.isfinite(value)
                or value < 0 or (name != "max_contact_n" and value > 1)):
            raise ValueError(f"invalid gate {name}")
    intervals, decisions = [], []
    for (exp, group), rows in groups.items():
        wins = unsafe = missed = 0
        peak = 0
        for n, trial in enumerate(rows, start=1):
            wins += trial["success"]
            missed += trial["deadline_missed"]
            peak = max(peak, trial["peak_contact_n"])
            # At most one unsafe event per trial, even if several conditions fail.
            unsafe += bool(trial["unsafe"] or trial["deadline_missed"]
                           or trial["peak_contact_n"] > gates["max_contact_n"])
            if n in sizes or n == len(rows):
                intervals.append(dict(experiment=exp, group=group,
                                      **interval(wins, n, cfg["confidence"])))
        decisions.append(evaluate(intervals[-1], unsafe, peak, missed, gates))
    return intervals, decisions


def teaching_examples(confidence):
    examples = [dict(source="illustration", **interval(k, n, confidence))
                for k, n in ((9, 10), (92, 100), (920, 1000))]
    # A fixed teaching case remains a counterexample when the lab gates are edited.
    gates = dict(min_success_lower=0.80, max_unsafe_rate=0.02,
                 max_contact_n=250.0, max_deadline_miss_rate=0.01)
    case = evaluate(interval(99, 100), 4, 90.0, 0, gates)
    return examples, dict(source="illustration", **case)
