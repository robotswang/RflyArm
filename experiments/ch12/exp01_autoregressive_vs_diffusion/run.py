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
from common.policies import Autoregression, Diffusion, calibrate, dataset, demonstrations, train_generate
from common.contact import rollout


def main():
    parser = argparse.ArgumentParser(description="同批示范下的自回归与扩散生成")
    add_session_arguments(parser)
    parser.add_argument("--reference", type=Path, help="实验 7.2 的 trials.csv 用于标定量级")
    args = parser.parse_args()
    cfg = load_config(HERE)
    if args.reference:
        calibrate(cfg, args.reference)
    out = HERE / "outputs"
    data = dataset(cfg)
    repeats = cfg["samples_per_scene"]
    if not 2 <= repeats <= 32:
        parser.error("samples_per_scene must be in [2, 32]")
    scenes = np.repeat(data[2], repeats, axis=0)
    reference = [demonstrations(scenes, sign, cfg) for sign in (-1, 1)]
    trials, curves, losses, table = [], [], [], []
    plans, cases = [], []
    metrics = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    h = cfg["horizon"]
    ticks = np.arange(1, h+1)
    for col, (policy, label, color) in enumerate(((Autoregression, "自回归", "#006f79"),
                                                  (Diffusion, "扩散", "#c25225"))):
        generated, train = train_generate(policy, cfg, data, repeats)
        losses.extend(train)
        cases.append(dict(plan=generated[0], label=label, chunk=1))
        # Assign ONE closest reference to the entire sequence, never choose per tick.
        d = np.linalg.norm(generated[None, :, :, :2] - np.array(reference)[:, :, :, :2], axis=-1)
        err = d[np.argmin(np.mean(d**2, axis=-1), axis=0), np.arange(len(generated))]
        smooth = np.sqrt(np.mean(np.sum(np.diff(generated[:, :, :2], n=2, axis=1)**2, axis=2), axis=1))
        modes = []
        rows = []
        for idx, (plan, scene) in enumerate(zip(generated, scenes)):
            result, trace = rollout(plan, scene, cfg, h)
            x = plan[np.argmin(abs(plan[:, 1]-6)), 0]
            mode = "left" if x < -1.45 else "right" if x > 1.45 else "center"
            modes.append(mode)
            key = dict(policy=label, scene=idx//repeats, sample=idx%repeats)
            rows.append(dict(**key, mode=mode, smooth_mm=smooth[idx],
                             mean_error_mm=err[idx].mean(), final_error_mm=err[idx,-1], **result))
            plans.extend(dict(**key, error_mm=e, **r) for e, r in zip(err[idx], trace))
        trials.extend(rows)
        dual = np.mean([{"left","right"} <= set(modes[i:i+repeats])
                        for i in range(0, len(modes), repeats)])
        avg = err.mean(axis=0)
        curves.extend(dict(policy=label, tick=t, error_mm=v, cumulative_mm=c)
                      for t,v,c in zip(ticks, avg, avg.cumsum()))
        wins = sum(r["success"] for r in rows)
        metrics[label + "模型成功"] = f"{wins}/{len(rows)}"
        metrics[label + "双路覆盖"] = f"{dual:.0%}"
        table.append([label, f"{wins/len(rows):.1%}", f"{dual:.1%}", f"{smooth.mean():.3f}",
                      f"{avg[0]:.3f}", f"{avg.sum():.2f}", sum(r["collision"] for r in rows)])
        ax = axes[0, col]
        for path in generated[:repeats]:
            ax.plot(path[:, 0], path[:, 1], lw=1.6, color=color, alpha=.8)
        for family in reference:
            ax.plot(family[0,:,0], family[0,:,1], "--", color="#63758b", lw=1.2)
        ax.fill_between([-1.45, 1.45], 5, 7.5, color="#ddae55", alpha=.45)
        ax.set(title=f"{label}　首个场景的 {repeats} 条动作序列", xlabel="侧向指令 (mm)",
               ylabel="推进指令 (mm)", xlim=(-5, 5))
        axes[1, 0].plot(ticks, avg, color=color, label=label)
        axes[1, 1].plot(ticks, avg.cumsum(), color=color, label=label)
    for ax, title in zip(axes[1], ["各步指令位置误差", "累计指令位置误差"]):
        ax.set(xlabel="步数", ylabel="误差 (mm)", title=title)
        ax.legend()
        ax.grid(axis="y")
    for name, records in [("training", losses), ("trials", trials), ("trajectories", plans), ("errors", curves)]:
        save_csv(out / (name + ".csv"), records)
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    live = compare(args, cfg, data[2][0], cases, out)
    for line, result in zip(table, live):
        line.extend([f'{result["peak_n"]:.1f}', f'{result["rotation_deg"]:.1f}',
                     "是" if result["success"] else "否"])
    report(out, title="实验 12.1　自回归与扩散策略的对比", config=cfg, metrics=metrics,
           analysis=(f"采用两种策略在首个测试场景生成的首条轨迹。"
                     f"仿真实测松动量分别为 {live[0]['rotation_deg']:.1f}°、{live[1]['rotation_deg']:.1f}°。"
                     "实测成功还需避开虚拟禁区并满足力与位置约束。单条实测仅用于核对控制链路。"
                     f"局部模型中每个场景都存在左右两条可行路线。首个场景的虚线给出示范，黄色区为禁入区。"
                     f"本批自回归与扩散分别有 {table[0][6]} 和 {table[1][6]} 条轨迹进入禁入区。"
                     "确定性的平方误差回归容易把两个方向平均，且前一步误差会回流。"
                     "扩散从不同噪声联合生成整段动作，能表达多个模式，但去噪也会产生局部抖动。"
                     "双路覆盖按每个场景内是否同时采到左右路线统计。平滑度为位置二阶差分的均方根，越低越平滑。"),
           note=(f"Isaac Sim 与 ROS 2 驱动锚定机械臂，各部署一次。表中最右三列为实测结果。局部模型训练与统计使用{len(data[0])} 条程序示范，{len(data[2])} 个独立测试场景。"
                 "重复采样不等于独立场景。" + ("第 7 章记录仅标定力和角度。" if args.reference else "")),
           figures=[("live.png", "Isaac Sim 锚定操作 · 橙色为教学禁区，虚线为松动角门限"),
                    ("comparison.png", "局部模型 · 两条可行路线与生成误差")], headless=args.headless,
           headers=["策略", "模型成功率", "双路覆盖", "平滑度 (mm/步²)", "首步误差 (mm)", "累计误差 (mm)", "模型碰撞", "实测峰值 (N)", "实测松动 (°)", "实测成功"],
           rows=table)


if __name__ == "__main__":
    main()
