from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import bootstrap
if __name__ == "__main__":
    bootstrap(__file__)
from experiments.ch07.common.ros_session import Session, bootstrap as load_ros, add_session_arguments
if __name__ == "__main__":
    load_ros(__file__)
from common.lab import save_csv, report, plt, load_config

import argparse
import numpy as np
from contact import simulate, replay
from live import START, live_trial, live_plot


def main():
    parser = argparse.ArgumentParser(description="Contact and slip using tangential speed, force and torque")
    add_session_arguments(parser)
    parser.add_argument("--friction-scale", type=float, help="Live scene friction multiplier")
    parser.add_argument("--input", type=Path, help="Optional measured CSV trajectory for independent replay")
    args = parser.parse_args()
    cfg = load_config(HERE)
    if args.friction_scale is not None:
        cfg["friction_scale"] = args.friction_scale
    if (not 0 < cfg["friction_scale"] <= 10 or not cfg["contact_n"] < cfg["live_force_limit_n"]
            or not 0 < cfg["twist_start_s"] < cfg["drop_start_s"] < cfg["drop_end_s"] < cfg["duration_s"]
            or not 0 < cfg["reduced_mu"] < cfg["nominal_mu"] or not 0 < cfg["slow_ratio"] < 1
            or not 0 < cfg["contact_n"] < cfg["normal_n"] <= cfg["max_force_n"]
            or not all(np.isfinite(v) and v>0 for k,v in cfg.items() if k!="seed")
            or cfg["dt_s"] > cfg["dwell_s"] or cfg["duration_s"]/cfg["dt_s"] > 100000):
        parser.error("Invalid simulation timing or contact configuration")
    checks = replay(args.input, cfg) if args.input else []
    out = HERE/"outputs"
    if checks:
        cfg["replay_file"] = args.input.name
        out = out/"with_replay"
    with Session(attach=args.attach, headless=args.headless, arm_position=START) as sim:
        measured = live_trial(sim, cfg)
    save_csv(out/"live.csv", measured)
    live_plot(plt, out, measured)
    correction = next((r for r in measured if r["next_action"]=="reduce_twist"), None)
    start = next((r for r in measured if r["next_action"]=="start_twist"), None)
    peak_live = max(r["force_n"] for r in measured)
    event = (f"{correction['t_s']:.2f} s" if correction else "未触发")
    turn = f"{start['progress_deg']-measured[-1]['progress_deg']:.2f}°" if start else "未旋拧"
    action = (f"在 {event} 告警，将俯仰目标从 {correction['target_rad']:.2f} 改为 "
              f"{correction['next_target_rad']:.2f} rad，最终实测 {measured[-1]['pitch_rad']:.2f} rad。"
              if correction else "本次未触发缩小旋拧幅度。")
    if measured[-1]["stage"]=="release":
        action += "超力或接触不足，已下发释放指令。"
    curves, table, summary, all_rows = [], [], [], []
    for name, drop, feedback in [("恒定摩擦",False,False), ("降摩擦不修正",True,False), ("降摩擦闭环",True,True)]:
        records, alarm = simulate(cfg, drop, feedback)
        peak = max(r["force_n"] for r in records)
        end = records[-1]
        summary.append(dict(mode=name, alarm_s=alarm, peak_n=peak, lost_mm=end["lost_mm"],
                            angle_deg=end["angle_deg"], adjusted_samples=sum(r["correcting"] for r in records)))
        all_rows.extend(dict(mode=name, **r) for r in records)
        curves.append((name,records))
        table.append([name, "无" if alarm is None else f"{alarm:.3f}", f"{peak:.1f}",
                      f'{end["lost_mm"]:.2f}', f'{end["angle_deg"]:.1f}'])
    save_csv(out/"telemetry.csv", all_rows)
    save_csv(out/"summary.csv", summary)
    fig, axs = plt.subplots(2,2,figsize=(12,7),layout="constrained",sharex=True)
    for ax, (key,title) in zip(axs.flat,[("force_n","夹持法向合力 (N)"), ("torque_nm","传递力矩 (N·m)"),
                                         ("slip_m_s","相对滑速 (mm/s)"), ("angle_deg","累积松动角 (°)")]):
        for (name,records), color in zip(curves, ["#365776","#d3601b","#098179"]):
            ax.plot([r["t_s"] for r in records], [(1000 if key=="slip_m_s" else 1)*r[key] for r in records],
                    color=color, lw=1.65, label=name)
        ax.axvspan(cfg["drop_start_s"],cfg["drop_end_s"],alpha=.10,color="#c68829")
        if summary[-1]["alarm_s"] is not None:
            ax.axvline(summary[-1]["alarm_s"],ls="--",lw=1,color="#84593e")
        ax.set(ylabel=title)
        ax.grid(True)
    axs[0,0].legend(fontsize=9)
    axs[1,0].axhline(cfg["speed_threshold_m_s"]*1000,color="#6f4054",ls=":")
    axs[1,1].plot([r["t_s"] for r in curves[-1][1]], [r["last_image_deg"] for r in curves[-1][1]],
                  label="闭环最近可用图像", lw=1.3,ls="--",color="#542e64",drawstyle="steps-post")
    axs[1,1].legend(fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("时间 (s)")
    fig.savefig(out/"slip.png",dpi=150)
    plt.close(fig)
    figures = [("live.png", "Isaac Sim 实测。蓝线标记旋拧或释放决策，橙线标记缩小旋拧目标，未接触时滑速留空"),
               ("slip.png", "阴影为摩擦对照与遮挡时间段，竖虚线为闭环首次告警，点线为滑速门限")]
    differential = summary[1]["lost_mm"]-summary[2]["lost_mm"]
    change = summary[2]["angle_deg"]-summary[1]["angle_deg"]
    note = ("首图和顶部指标来自 Isaac Sim 与 ROS 2 的单次锚定旋拧。"
            "下方三组表格和第二幅图来自独立单轴模型，专用于控制摩擦变化时刻。")
    analysis = (f"仿真摩擦倍率 {cfg['friction_scale']:.2f}。{action}"
                "检测依据接触力、腕力矩残差和切向相对速度，告警不能直接证明宏观打滑。"
                f"在单轴模型中，闭环相对降摩擦不修正组，累计滑移变化 {-differential:+.2f} mm，松动角变化 {change:+.1f}°。"
                "告警后下一步增大法向夹持力并降低旋速。应同时查看夹紧力代价和进度，避免靠停止全部动作得到很小的滑移。"
                "遮挡时图像保留上次角度，无法及时观察夹持面之间的相对滑动。")
    if checks:
        save_csv(out/"replay.csv", checks)
        alerts = [r for r in checks if r["detector"]=="suspected_slip"]
        gaps = sum(r["detector"]=="unobserved" for r in checks)
        note += "附加图独立读取外部记录，未干预原任务。"
        analysis += (f"\n附加回放共 {len(checks)} 帧，其中 {len(alerts)} 帧满足疑似滑移条件，{gaps} 个接触帧缺滑速。"
                     "腕部力矩模长与空载中位数的差值会受姿态和惯性影响。没有独立滑移真值，不能由告警帧数推断检测准确率。")
        fig, axs = plt.subplots(4,1,figsize=(11,7.5),layout="constrained",sharex=True)
        for ax, (key,label) in zip(axs,[("force_n","接触力 (N)"),("residual_nm","腕力矩残差 (N·m)"),
                                         ("slip_m_s","滑速 (m/s)"),("progress_deg","剩余角度 (°)")]):
            ax.plot([r["t_s"] for r in checks],[r[key] for r in checks],color="#235b82")
            ax.scatter([r["t_s"] for r in alerts],[r[key] for r in alerts],s=9,color="#bb511d",zorder=3)
            ax.set_ylabel(label)
            ax.grid(True)
        axs[-1].set_xlabel("时间 (s)")
        fig.savefig(out/"replay.png",dpi=150)
        plt.close(fig)
        figures.append(("replay.png","外部记录独立诊断，橙色点为疑似滑移帧"))
    report(out,title="实验 6.2　接触力与滑移检测",config=cfg,headless=args.headless,
           note=note,analysis=analysis,figures=figures,rows=table,
           headers=["教学工况","首次告警 (s)","法向峰值 (N)","累计滑移 (mm)","松动角 (°)"],
           metrics={"实测帧数":len(measured), "夹持峰值":f"{peak_live:.1f} N",
                    "缩小旋拧目标":event, "实际旋拧增量":turn})
    print("ROS", len(measured), event, turn, action)
    print("contact", table)


if __name__=="__main__":
    main()
