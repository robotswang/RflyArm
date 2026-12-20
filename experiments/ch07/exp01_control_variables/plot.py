"""Plot the paired control trials using their saved ROS measurements."""

import csv
from collections import defaultdict
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from rflyarm.experiment import plot_fonts

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


CONDITIONS = {"baseline": "基准条件", "wind": "风速变化", "lamp": "灯位变化",
              "thrust_limit": "推力受限"}
COLORS = {"PD": "#086C80", "PID": "#CE5823"}
INK = "#18364B"


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _finish(fig, out, title, note):
    fig.suptitle(title, x=0.072, y=0.976, ha="left", fontsize=16, weight="bold", color=INK)
    fig.text(0.072, 0.03, note, color="#506274", fontsize=10)
    fig.tight_layout(rect=(0.01, 0.072, 0.99, 0.965), h_pad=1.6, w_pad=1.5)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _attitude(out, seed, traces):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey="row")
    for col, (controller, color) in enumerate(COLORS.items()):
        rows = traces.get(("baseline", controller, seed), [])
        for row, (angle, label) in enumerate([("roll", "横滚角"), ("pitch", "俯仰角")]):
            ax = axes[row, col]
            t = [float(r["t_s"]) for r in rows]
            ax.plot(t, [float(r[angle + "_deg"]) for r in rows], color=color, label="测量")
            ax.plot(t, [float(r[angle + "_ref_deg"]) for r in rows],
                    color="#556577", lw=1.5, ls="--", label="目标")
            if row == 0:
                ax.set_title(controller, color=color, loc="left")
                ax.legend(ncol=2, loc="best")
            else:
                ax.set_xlabel("仿真时间 (s)")
            if col == 0:
                ax.set_ylabel(label + " (°)")
    _finish(fig, out / "attitude_response.png", "基准条件下的姿态跟踪",
            f"配对种子 {seed}    实线为测量值，虚线为各控制器的位置外环给出的目标值。")


def _tracking(out, conditions, traces):
    ncols = min(2, len(conditions))
    nrows = (len(conditions) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.2 * nrows + 1.1), squeeze=False)
    for ax, condition in zip(axes.flat, conditions):
        for controller, color in COLORS.items():
            by_time = defaultdict(list)
            count = 0
            for (case, name, _), rows in traces.items():
                if (case, name) != (condition, controller):
                    continue
                count += 1
                for row in rows:
                    t = round(float(row["t_s"]), 6)
                    by_time[t].append(100 * float(row["position_error_m"]))
            if not by_time:
                continue
            times = sorted(by_time)
            means = [np.mean(by_time[t]) for t in times]
            ax.plot(times, means, color=color, label=f"{controller}   n={count}")
        ax.set_title(CONDITIONS[condition], loc="left", color=INK)
        ax.set(xlabel="仿真时间 (s)", ylabel="平均位置误差 (cm)", ylim=(0, None))
        if ax.lines:
            ax.legend()
    for ax in list(axes.flat)[len(conditions):]:
        ax.set_visible(False)
    _finish(fig, out / "tracking_error.png", "不同条件下的位置跟踪误差",
            "n 为有轨迹记录的试验数。曲线按当前时刻的有效样本求均值，提前终止后不补值。")


def _success(out, conditions, results, paired):
    fig, ax = plt.subplots(figsize=(10, 5.4))
    x = np.arange(len(conditions))
    for controller, color in COLORS.items():
        offset = -0.18 if controller == "PD" else 0.18
        rates, labels = [], []
        for condition in conditions:
            seeds = paired[condition]
            k = sum(results[condition, controller][s] for s in seeds)
            rates.append(k / len(seeds) if seeds else np.nan)
            labels.append(f"{k}/{len(seeds)}" if seeds else "")
        bars = ax.bar(x + offset, rates, width=0.32, color=color, label=controller)
        ax.bar_label(bars, labels=labels, padding=4, color=INK)
    ax.set_xticks(x, [CONDITIONS[c] if paired[c] else CONDITIONS[c] + "（未配对）"
                      for c in conditions])
    ax.set(ylim=(0, 1.14), xlim=(-0.58, len(x) - 0.42), ylabel="成功率")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks(np.linspace(0, 1, 6))
    fig.legend(loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.988))
    note = "仅统计两种控制器均完成记录的相同种子。柱顶数字为成功次数 / 配对数。"
    if any(len(paired[c]) < 10 for c in conditions):
        note += "  小样本结果仅供观察。"
    _finish(fig, out / "success_rate.png", "同一条件下的配对成功率", note)


def render(out: Path):
    out = Path(out)
    results = defaultdict(dict)
    traces = defaultdict(list)
    for row in _read(out / "trials.csv"):
        results[row["condition"], row["controller"]][int(row["seed"])] = int(row["success"])
    for row in _read(out / "telemetry.csv"):
        traces[row["condition"], row["controller"], int(row["seed"])].append(row)
    conditions = [c for c in CONDITIONS if any((c, k) in results for k in COLORS)]
    if not conditions:
        raise ValueError("No experiment 1 trials to plot")
    paired = {c: results[c, "PD"].keys() & results[c, "PID"].keys() for c in conditions}
    with plt.rc_context({
        "font.family": plot_fonts(), "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C8D4DE",
        "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": "#E0E8EF", "legend.frameon": False, "lines.linewidth": 2,
    }):
        seed = next((s for s in results["baseline", "PD"] if s in paired.get("baseline", ())
                     and all(("baseline", k, s) in traces for k in COLORS)), None)
        if seed is not None:
            _attitude(out, seed, traces)
        _tracking(out, conditions, traces)
        _success(out, conditions, results, paired)


if __name__ == "__main__":
    render(Path(__file__).resolve().parent / "outputs")
