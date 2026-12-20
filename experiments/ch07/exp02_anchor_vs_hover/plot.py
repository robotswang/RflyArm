"""Render a paired comparison from the saved experiment 7.2 tables."""

import csv
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from rflyarm.experiment import plot_fonts

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


def load(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def render(out):
    trials = load(out / "trials.csv")
    traces = load(out / "trajectory.csv")
    forces = load(out / "contact.csv")
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    seeds = sorted({int(row["seed"]) for row in trials})
    groups = [("anchor", "锚定", "#086C80"), ("hover", "悬停", "#CE5823")]
    plt.rcParams.update({
        "font.family": plot_fonts(),
        "axes.unicode_minus": False, "axes.titleweight": "bold",
        "axes.labelcolor": "#32465B", "text.color": "#192F48",
        "axes.edgecolor": "#A1AFBB", "axes.spines.right": False,
        "axes.spines.top": False, "xtick.color": "#45596A", "ytick.color": "#45596A",
        "font.size": 10, "axes.titlepad": 10, "axes.axisbelow": True,
    })
    fig = plt.figure(figsize=(14, 9), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    space = fig.add_subplot(grid[0, 0], projection="3d")
    load_ax = fig.add_subplot(grid[0, 1:])
    drift, angle, rate = [fig.add_subplot(grid[1, j]) for j in range(3)]
    fig.suptitle(f"7.2   锚定与悬停的单次旋拧对比    {len(seeds)} 对试验    Y 向风速 {cfg.get('wind_y_mps', 0):g} m/s", fontsize=17)
    space.set_title("末端轨迹")
    for axis, name in zip((space.xaxis, space.yaxis, space.zaxis), "XYZ"):
        axis.set_label_text(f"{name} (m)")
        axis.set_tick_params(labelsize=8)
    space.set_box_aspect((1.0, 1.0, 0.85), zoom=0.82)
    space.xaxis.set_major_locator(MaxNLocator(nbins=3))
    space.view_init(elev=23, azim=-55)
    load_ax.set_title("夹爪与灯泡的接触力")
    load_ax.set_ylabel("各接触点法向力之和 (N)")
    drift.set_title("基座位置偏移")
    drift.set_ylabel("相对初始位置的距离 (mm)")
    angle.set_title("单次旋拧角度")
    angle.set_ylabel("灯泡松动角增量 (°)")
    angle.set_xlabel("配对试验序号")
    rate.set_title("成功率")
    rate.set_ylim(0, 1.16)
    rate.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for ax in (drift, angle, load_ax, rate):
        ax.grid(axis="y", color="#DBE4EA")
    for ax in (drift, load_ax):
        ax.set_xlabel("仿真时间 (s)")
    load_ax.axhline(cfg["force_limit_n"], ls="--", color="#64748B", lw=1.2, label="接触力门限")
    angle.axhline(cfg["success_deg"], ls="--", color="#64748B", lw=1.2, label="成功门限")
    index = np.arange(1, len(seeds) + 1)
    angle.set_xticks(index[::max(1, len(index) // 8)])

    for j, (mode, title, color) in enumerate(groups):
        group = {int(r["seed"]): r for r in trials if r["group"] == mode}
        for i, seed in enumerate(seeds):
            style = dict(color=color, alpha=1 if i == 0 else 0.3, lw=1.6 if i == 0 else 1)
            if i == 0:
                style["label"] = title

            def values(rows, *fields):
                series = [[float(r[k]) for k in fields] for r in rows
                          if r["group"] == mode and int(r["seed"]) == seed]
                return np.asarray(series).T

            space.plot(*values(traces, "tcp_x_m", "tcp_y_m", "tcp_z_m"), **style)
            drift.plot(*values(traces, "t_s", "base_drift_mm"), **style)
            load_ax.plot(*values(forces, "t_s", "contact_n"), **style)
        rotations = [float(group[s]["rotation_deg"]) for s in seeds]
        angle.bar(index + (j - 0.5) * 0.35, rotations, 0.34, color=color, label=title)
        successes = sum(int(r["success"]) for r in group.values())
        fraction = successes / len(group)
        rate.bar(title, fraction, color=color, width=0.55)
        rate.text(j, fraction + 0.025, f"{fraction:.1%}  ({successes}/{len(group)})",
                  ha="center", weight="bold", color=color)

    load_ax.set_ylim(bottom=-5, top=load_ax.get_ylim()[1] * 1.14)
    load_ax.legend(loc="upper left", frameon=False, ncol=3)
    fig.savefig(out / "comparison.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "outputs"
    for data in [out, *out.glob("wind_y_*")]:
        if (data / "trials.csv").is_file():
            render(data)
