"""Plot synthetic examples and measured data without pooling trial groups."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from rflyarm.experiment import plot_fonts

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def _intervals(ax, rows, labels):
    for y, row in enumerate(rows):
        ax.plot([row["lower"], row["upper"]], [y, y], color="#1d6585",
                lw=2.5, marker="|", markersize=10)
        ax.scatter(row["success_rate"], y, color="#103951", s=38, zorder=3)
    ax.set(yticks=range(len(rows)), yticklabels=labels, xlim=(-0.025, 1.025),
           ylim=(len(rows) - 0.5, -0.5))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", color="#e2e8f0")


def draw(examples, decisions, path):
    plt.rcParams.update({"font.family": plot_fonts(),
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlepad": 12})
    n = len(decisions)
    height = max(2, 0.38 * n + 1)
    fig = plt.figure(figsize=(13, 3.5 + height), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2.2, height], width_ratios=[1.35, 1])
    fig.suptitle(f"实验 7.3    成功率与独立门限    ·    {examples[0]['confidence']:.1%} "
                 "Clopper–Pearson 区间", fontsize=15, weight="bold")
    a, b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    _intervals(a, examples, [f"{r['k']} / {r['n']}" for r in examples])
    a.set_title("教学示例    成功次数 / 试验次数")
    widths = [100 * r["width"] for r in examples]
    b.bar([str(r["n"]) for r in examples], widths, color="#2d8576", width=0.55)
    for i, w in enumerate(widths):
        b.text(i, w, f"{w:.1f}", ha="center", va="bottom")
    b.set_ylim(0, max(widths) * 1.2)
    b.set_title("教学示例    各样本量的区间宽度（百分点）")
    if n:
        a, b = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
        labels = [f"{r['experiment']} / {r['group']}    {r['k']}/{r['n']}" for r in decisions]
        _intervals(a, decisions, labels)
        a.set_title("仿真记录    分组成功率与区间")
        checks = ["success_ok", "safety_ok", "force_ok", "timing_ok", "passed"]
        b.set(xticks=range(5), xticklabels=["成功率下界", "安全", "接触力", "实时性", "合取"],
              xlim=(-0.5, 4.5), yticks=[], ylim=(n - 0.5, -0.5))
        b.set_title("仿真记录    独立门限与合取判定")
        for y, row in enumerate(decisions):
            for x, field in enumerate(checks):
                ok = row[field]
                b.text(x, y, "通过" if ok else "未通过", ha="center", va="center",
                       color="#146453" if ok else "#a23824",
                       weight="bold" if x == 4 else "normal")
    else:
        ax = fig.add_subplot(grid[1, :])
        ax.axis("off")
        ax.text(0.5, 0.5, "未读取到仿真记录，暂不判定。请先运行实验 1 或实验 2。",
                ha="center", va="center")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
