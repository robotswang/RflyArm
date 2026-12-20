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
from common.lab import save_csv, report, plt, load_config
from common.live import compare

import argparse
import numpy as np
from common.contact import rollout
from common.policies import Diffusion, calibrate, dataset, train_generate


def main():
    parser = argparse.ArgumentParser(description="动作块长度、反馈节奏和安全过滤")
    add_session_arguments(parser)
    parser.add_argument("--reference", type=Path, help="实验 7.2 的 trials.csv 用于标定量级")
    args = parser.parse_args()
    cfg = load_config(HERE)
    if args.reference:
        calibrate(cfg, args.reference)
    out = HERE / "outputs"
    lengths = cfg["chunk_lengths"]
    h = cfg["horizon"]
    if (not isinstance(lengths, list) or len(lengths) < 2 or
            any(type(k) != int or not 1 <= k <= h for k in lengths)
            or 1 not in lengths or len(set(lengths)) < len(lengths)):
        parser.error("Use different integer chunk lengths in [1, horizon], including 1")
    if not 0 < cfg["base_shift_mm"] <= 4:
        parser.error("base_shift_mm must be in (0, 4]")
    lengths = sorted(lengths)
    data = dataset(cfg)
    plans, losses = train_generate(Diffusion, cfg, data)
    save_csv(out/"training.csv", losses)
    rng = np.random.default_rng(cfg["seed"] + 3)
    shifts = rng.uniform(0.75, 1.25, len(plans)) * cfg["base_shift_mm"]
    onsets = rng.integers(int(np.ceil(.68*h)), int(np.ceil(.88*h)), len(plans))
    summaries, trials, traces = [], [], []
    for chunk in lengths:
        for guard in (False, True):
            batch = []
            for i, (plan, scene) in enumerate(zip(plans, data[2])):
                result, trace = rollout(plan, scene, cfg, chunk, guard, shifts[i], onsets[i])
                key = dict(chunk=chunk, guard=int(guard), scene=i)
                batch.append(dict(**key, shift_mm=shifts[i], shift_tick=onsets[i]+1, **result))
                traces.extend(dict(**key, **r) for r in trace)
            trials.extend(batch)
            summaries.append(dict(
                chunk=chunk, guard=int(guard), updates=(h+chunk-1)//chunk,
                n=len(batch), successes=sum(r["success"] for r in batch),
                overforce=sum(r["unsafe"] for r in batch),
                max_peak_n=max(r["peak_n"] for r in batch),
                blocked_ticks=sum(r["blocked_ticks"] for r in batch),
                mean_angle_deg=np.mean([r["rotation_deg"] for r in batch])))
    for name, records in [("trials", trials), ("telemetry", traces), ("summary", summaries)]:
        save_csv(out/(name+".csv"), records)

    # Show both traces for the same seed to make the intervention inspectable.
    fig, (load, peak, rate) = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained",
                                          gridspec_kw={"width_ratios":[1.6, 1, 1]})
    points = np.arange(len(lengths))
    for guard, color, label in [(0, "#bf5127", "原始动作"), (1, "#006f79", "逐步过滤")]:
        selected = [r for r in traces if r["scene"] == 0 and r["chunk"] == lengths[-1] and r["guard"] == guard]
        load.plot([r["tick"] for r in selected], [r["contact_n"] for r in selected], lw=2,
                  label=label, color=color)
        if guard:
            blocked = [r for r in selected if r["blocked"]]
            load.scatter([r["tick"] for r in blocked], [r["contact_n"] for r in blocked], marker="x",
                         color="#1b3549", zorder=4, s=44, label="干预")
        group = [r for r in summaries if r["guard"] == guard]
        offset = points + (guard - 0.5)*0.38
        peak.bar(offset, [r["max_peak_n"] for r in group], .36, color=color)
        rate.bar(offset, [100*r["successes"]/r["n"] for r in group], .36, color=color)
    for ax in (load, peak):
        ax.axhline(cfg["force_limit_n"], ls="--", color="#5b6e7b", lw=1.2)
        ax.set_ylabel("接触力 (N)")
    load.set(title=f"首个场景 · 每 {lengths[-1]} 步反馈", xlabel="步数")
    load.legend(loc="upper left")
    for ax in (peak, rate):
        ax.set(xticks=points, xticklabels=lengths, xlabel="动作块长度（步）")
    peak.set_title("批次最大接触力")
    rate.set(title="闭环成功率", ylabel="成功率 (%)", ylim=(0, 106))
    fig.savefig(out/"chunks.png", dpi=150)
    plt.close(fig)

    cases = [dict(plan=plans[0], label=f"{length} 步" + (" + 过滤" if guard else ""),
                  chunk=length, guard=guard, shift=shifts[0], onset=onsets[0])
             for length, guard in ((1, False), (lengths[-1], False), (lengths[-1], True))]
    live = compare(args, cfg, data[2][0], cases, out)
    interventions = sum(r["blocked_ticks"] for r in summaries)
    raw, safe = [sum(r["overforce"] for r in summaries if r["guard"] == flag) for flag in (0, 1)]
    report(out, title="实验 12.2　动作分块与安全过滤的闭环", config=cfg,
           metrics={"配对场景": len(plans), "接触力上限": f'{cfg["force_limit_n"]:g} N',
                    "实测拦截步数": live[-1]["blocked"], "模型超力次数（关 → 开）": f"{raw} → {safe}"},
           analysis=(f"同一扩散样本在 Isaac Sim 中按单步、最长块、最长块加过滤分别执行一次，"
                     f"实测峰值为 {live[0]['peak_n']:.1f}、{live[1]['peak_n']:.1f}、{live[2]['peak_n']:.1f} N。"
                     "叉号表示动作修正，预测超限不意味着物理接触必然超限。"
                     f"下表为局部模型全部配对结果，共修正 {interventions} 步。扩散策略提出名义轨迹，每个动作块只在起点更新基座偏移。块长从 1 步增加到 {lengths[-1]} 步时，"
                     f"上层每条轨迹更新次数由 {h} 降至 {summaries[-1]['updates']}，未过滤的超力试验由 "
                     f"{summaries[0]['overforce']} 次变为 {summaries[-2]['overforce']} 次。"
                     "逐步过滤用当前偏移预测下一步接触力，超限时沿法向回缩，底层伺服继续跟踪修正指令。"
                     "过滤只处理超力，不能保证绕障和旋拧成功。图中虚线为力上限。"),
           note="ROS 2 实测夹爪与灯泡的法向力。静态压缩模型用于过滤，阶跃施加到 TCP 指令。局部模型按块长和过滤状态做全组合对照。"
                + ("力与角度按第 7 章试验中位数标定。" if args.reference else ""),
           figures=[("live.png","Isaac Sim 锚定操作 · 叉号为拦截步，虚线为松动角门限"),
                    ("chunks.png","局部模型 · 原始动作与逐步过滤对比")], headless=args.headless,
           headers=["块长", "过滤", "反馈次数", "成功", "超力试验", "修正步数", "力峰值 (N)", "平均转角 (°)"],
           rows=[[r["chunk"], "开" if r["guard"] else "关", r["updates"], f'{r["successes"]}/{r["n"]}',
                  r["overforce"], r["blocked_ticks"], f'{r["max_peak_n"]:.1f}', f'{r["mean_angle_deg"]:.2f}']
                 for r in summaries])


if __name__ == "__main__":
    main()
