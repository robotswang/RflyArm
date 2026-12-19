from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import bootstrap
if __name__ == "__main__":
    bootstrap(__file__)
from experiments.ch07.common.ros_session import add_session_arguments, bootstrap as load_ros
if __name__ == "__main__":
    load_ros(__file__)
from common.deployment import deploy
from common.lab import save_csv, report, plt, load_config

import argparse
import numpy as np
from common.lamp import ACTIONS, GRID, STYLES, configure, evaluate, learn, mean


LABELS = {"BC": "行为克隆", "Q": "Q 学习"}


def train(cfg, out):
    history, episodes, training, policies, tracks = [], [], [], [], []
    frozen = {}
    for method in LABELS:
        count = cfg["expert_episodes" if method == "BC" else "q_episodes"]
        points = set(np.rint(np.geomspace(1, count, 14)).astype(int)) | {count}
        for trial in range(cfg["training_runs"]):
            seed = cfg["seed"] + 10000 * trial
            for ep, n, policy in learn(cfg, method, seed, points, training):
                val = [evaluate(cfg, policy, cfg["seed"] + 600000 + k)
                       for k in range(cfg["test_episodes"])]
                history.append(dict(method=method, train_seed=seed, episodes=ep, samples=n,
                                    val_rate=mean(val, "success"), val_return=mean(val, "total_reward")))
            if trial == 0:
                frozen[method] = policy.copy()
            for x, action in zip(GRID, policy):
                shift, twist = ACTIONS[action]
                policies.append(dict(method=method, train_seed=seed, x_mm=x, action_id=action,
                                     shift_mm=shift, twist=twist))
            for k in range(cfg["test_episodes"]):
                trial_id = dict(method=method, train_seed=seed, test_seed=cfg["seed"] + 800000 + k)
                trace = []
                result = evaluate(cfg, policy, trial_id["test_seed"], trace=trace)
                episodes.append(dict(**trial_id, **result))
                tracks.extend({**trial_id, **row} for row in trace)
    for name, rows in [("checkpoints", history), ("trials", episodes), ("training", training),
                       ("policies", policies), ("trajectories", tracks)]:
        save_csv(out / f"{name}.csv", rows)
    return history, episodes, frozen


def summarize(cfg, history, episodes, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    rows = []
    for index, (method, label) in enumerate(LABELS.items()):
        samples = [r for r in history if r["method"] == method]
        held = [r for r in episodes if r["method"] == method]
        points = sorted({r["episodes"] for r in samples})
        groups = [[r for r in samples if r["episodes"] == ep] for ep in points]
        ns = [mean(g, "samples") for g in groups]
        rates = np.array([[r["val_rate"] * 100 for r in g] for g in groups])
        axes[0].plot(ns, rates.mean(axis=1), "o-", label=label, color=STYLES[index], ms=5)
        axes[0].fill_between(ns, rates.min(axis=1), rates.max(axis=1),
                             color=STYLES[index], alpha=.18)
        values = [mean(held, key) * 100 for key in ("success", "unsafe", "timeout")]
        bars = axes[1].bar(np.arange(3) + (index - .5) * .35, values,
                           width=.35, color=STYLES[index], label=label)
        axes[1].bar_label(bars, fmt="%.1f", padding=2)
        spread = np.ptp(rates, axis=1).mean()
        rows.append([label, points[-1], f"{ns[-1]:.1f}", f"{spread:.1f}",
                     f"{mean(held, 'success'):.1%}", f"{mean(held, 'total_reward'):.2f}",
                     f"{mean(held, 'steps'):.2f}"])
    axes[0].set(title="不同训练种子的验证成功率", xlabel="平均训练样本数（对数轴）",
                ylabel="成功率 (%)", xscale="log")
    axes[1].set(title="留出测试集上的闭环表现", xticks=np.arange(3),
                xticklabels=["松动成功", "接触力超限", "超时"], ylabel="任务占比 (%)")
    for ax in axes:
        ax.set_ylim(-4, 118)
        ax.legend(loc="upper left", ncol=2, frameon=False)
        ax.grid(axis="y", alpha=.25)
    fig.savefig(out / "learning.png", dpi=155)
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description="换灯旋拧子任务中的行为克隆与 Q 学习")
    add_session_arguments(parser)
    parser.add_argument("--reference", type=Path, help="Optional experiment 7.2 trials.csv")
    args = parser.parse_args()
    cfg = load_config(HERE)
    configure(cfg, args.reference)
    out = HERE / "outputs"
    history, episodes, frozen = train(cfg, out)
    live_metrics, live_note = deploy(cfg, out, args,
                                     [(label, frozen[key], None) for key, label in LABELS.items()])
    rows = summarize(cfg, history, episodes, out)
    note = "专家来自规则控制器，训练、留出评估与阴影区间均为离散模型结果。仿真部署实时读取 ROS 2 末端位置和接触力，夹持确认后才转腕。"
    report(out, title="实验 11.1　模仿学习与强化学习的对比", config=cfg,
           metrics={**live_metrics,
                    "行为克隆 · 模型成功率": rows[0][4], "Q 学习 · 模型成功率": rows[1][4]},
           analysis=(live_note + f"每次训练平均用了 {rows[0][2]} 个专家状态动作对或 {rows[1][2]} 个试错转移。"
                     f"验证成功率在训练种子间的极差，按各自检查点平均为 {rows[0][3]} 和 {rows[1][3]} 个百分点。"
                     "行为克隆适合能覆盖关键状态的高质量示范。Q 学习可从非专家动作中修正选择，但探索可能超力。"
                     "两类样本获取成本不同。这里比较给定预算下的策略，不能据此推断普遍优劣。"),
           figures=[("deployment.png", "Isaac Sim 锚定对照 · ROS 2 实测"),
                    ("learning.png", "离散模型 · 训练进度与终止原因")], headless=args.headless, note=note,
           headers=["方法", "训练回合", "平均样本", "平均极差 (百分点)", "测试成功率", "平均回报", "平均步数"], rows=rows)


if __name__ == "__main__":
    main()
