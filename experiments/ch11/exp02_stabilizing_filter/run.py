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


from common.lamp import transition


def safety_filter(cfg):
    """Enumerate the nearest admissible command at every signed alignment error."""
    if not 0 < cfg["decay"] <= 1 or not 0 <= cfg["safe_twist_gap_mm"] <= 10:
        raise ValueError("Invalid contraction or twist tolerance")
    if not 1 <= cfg["pulse_step"] <= cfg["ticks"] or type(cfg["pulse_step"]) is not int:
        raise ValueError("pulse_step must be a tick index")
    if type(cfg["pulse_mm"]) is not int or not 0 <= cfg["pulse_mm"] <= 10:
        raise ValueError("pulse_mm must be a nonnegative integer no larger than 10")
    project = {}
    table = []
    for x in GRID.tolist():
        allowed = []
        for i, (u, twist) in enumerate(ACTIONS):
            gap = abs(x + u)
            force = transition(cfg, x, i, 0)[2]
            clf = gap**2 <= (1 - cfg["decay"]) * x**2
            safe = force <= cfg["force_limit_n"] and (not twist or gap <= cfg["safe_twist_gap_mm"])
            if clf and safe:
                allowed.append(i)
            table.append(dict(x_mm=x, action=i, u_mm=u, twist=twist, predicted_force_n=force,
                              contraction=int(clf), contact_allowed=int(safe), allowed=int(clf and safe)))
        if not allowed:
            raise ValueError(f"No admissible action at x={x}. Stop and reduce requested contraction.")
        for i, (u, twist) in enumerate(ACTIONS):
            def distance(j):
                v, spin = ACTIONS[j]
                return (u - v)**2 + (twist - spin)**2, abs(x + v), j
            project[x, i] = min(allowed, key=distance)
    return project, table


def compare(cfg, project, out):
    episodes, trajectories, policy_rows = [], [], []
    for trial in range(cfg["training_runs"]):
        seed = cfg["seed"] + 10000 * trial
        _, samples, policy = next(learn(cfg, "Q", seed, {cfg["q_episodes"]}))
        if trial == 0:
            frozen = policy.copy()
        for x, raw in zip(GRID, policy):
            policy_rows.append(dict(train_seed=seed, samples=samples, x_mm=x, proposal=raw,
                                    filtered=project[x, raw]))
        for k in range(cfg["test_episodes"]):
            for group, transform in [("raw", None), ("filtered", project)]:
                identity = dict(train_seed=seed, test_seed=cfg["seed"]+800000+k, group=group)
                trace = []
                result = evaluate(cfg, policy, identity["test_seed"], stress=True,
                                  project=transform, trace=trace)
                episodes.append({**identity, **result})
                trajectories.extend({**identity, **r} for r in trace)
                if transform and (result["nominal_violations"] or result["unsafe"]):
                    raise RuntimeError("Filtered command violated nominal constraints")
    save_csv(out / "policies.csv", policy_rows)
    save_csv(out / "trials.csv", episodes)
    save_csv(out / "trajectories.csv", trajectories)
    return episodes, trajectories, frozen


def summarize(out, cfg, episodes, trajectories, table):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    a, b, c, d = axs.flat
    rows = []
    for index, (group, label) in enumerate([("raw", "仅奖励"), ("filtered", "奖励与过滤")]):
        tests = [r for r in episodes if r["group"] == group]
        r0 = tests[0]
        trace = [r for r in trajectories if r["group"] == group and
                 r["train_seed"] == r0["train_seed"] and r["test_seed"] == r0["test_seed"]]
        t = [r["time_s"] for r in trace]
        a.plot([0, *t], [trace[0]["x_mm"], *[r["next_mm"] for r in trace]], "o-",
               label=label, color=STYLES[index], ms=4)
        b.plot(t, [r["force_n"] for r in trace], "o-", label=label, color=STYLES[index], ms=4)
        rates = [100 * mean(tests, k) for k in ("success", "unsafe", "timeout")]
        bars = d.bar(np.arange(3) + (index-.5)*.35, rates, width=.35, color=STYLES[index], label=label)
        d.bar_label(bars, fmt="%.1f", padding=2)
        rows.append([label, len(tests), f"{mean(tests, 'success'):.1%}",
                     *(sum(r[k] for r in tests) for k in ("unsafe", "nominal_violations",
                                                          "actual_increases", "changes", "steps"))])
    a.axvline(cfg["pulse_step"] * cfg["step_s"], ls=":", color="#67778b", label="扰动注入")
    b.axhline(cfg["force_limit_n"], ls="--", color="#67778b", label="接触力上限")
    a.set(title="首对试验的横向误差", xlabel="时间 (s)", ylabel="误差 (mm)")
    b.set(title="首对试验的接触力", xlabel="时间 (s)", ylabel="接触力 (N)")
    c.bar(GRID, [sum(r["allowed"] for r in table if r["x_mm"] == x) for x in GRID], color="#206882")
    c.axhline(len(ACTIONS), ls="--", color="#67778b", label="原始动作数")
    c.set(title="镇定与接触约束的交集", xlabel="横向误差 (mm)", ylabel="可选动作数", xticks=GRID[::2])
    d.set(title="各组全部测试回合", ylabel="占比 (%)", xticks=np.arange(3),
          xticklabels=["松动成功", "接触力超限", "超时"], ylim=(0, 125))
    for ax in axs.flat:
        ax.legend(fontsize=9, frameon=False, ncol=2)
        ax.grid(axis="y", alpha=.25)
    fig.savefig(out / "constraints.png", dpi=155)
    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description="旋拧过程中的离散镇定条件与动作投影")
    add_session_arguments(parser)
    parser.add_argument("--reference", type=Path, help="Optional experiment 7.2 trials.csv")
    args = parser.parse_args()
    cfg = load_config(HERE)
    configure(cfg, args.reference)
    out = HERE / "outputs"
    project, table = safety_filter(cfg)
    save_csv(out / "constraints.csv", table)
    episodes, trajectories, frozen = compare(cfg, project, out)
    live_metrics, live_note = deploy(cfg, out, args,
                                     [("仅奖励", frozen, None), ("奖励与过滤", frozen, project)])
    rows = summarize(out, cfg, episodes, trajectories, table)
    raw, filtered = rows
    report(out, title="实验 11.2　带镇定约束的策略学习", config=cfg,
           metrics={**live_metrics,
                    "过滤前 · 模型超力回合": raw[3], "过滤后 · 模型超力回合": filtered[3]},
           analysis=(live_note + f"同一批 Q 策略的名义收缩违规步数由 {raw[4]} 变为 {filtered[4]}。"
                     f"加入外扰后，过滤组仍有 {filtered[5]} 步的实际误差平方增加。"
                     "奖励惩罚影响平均回报，不能逐步排除违规动作。过滤器在学习器和执行层之间检查名义收缩和接触条件，"
                     "接触力上限与完成旋拧分别核算。"),
           figures=[("deployment.png", "Isaac Sim 锚定对照 · 虚线标记扰动、力上限与松动门限"),
                    ("constraints.png", "离散模型 · 首对轨迹、可行动作与整批终止原因")],
           headless=args.headless, note="V = x² 仅约束名义横向模型。实测反馈经毫米量化后查询策略，扰动直接叠加至关节逆解前的目标位置。实测超力触发释放，不能推断整机稳定。",
           headers=["策略", "回合", "成功率", "超力回合", "名义违规步", "实际增大步", "修正步", "总步数"], rows=rows)


if __name__ == "__main__":
    main()
