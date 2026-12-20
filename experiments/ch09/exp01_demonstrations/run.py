"""Acquire, segment and compare complete demonstrations and key states."""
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
from datetime import datetime
import numpy as np

from common.demo import EVENTS, entities, landmarks, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=int, metavar="N", help="Collect N human demonstrations with the keyboard")
    add_session_arguments(parser)
    args = parser.parse_args()
    c = load_config(HERE)
    out = HERE/"outputs"
    keyboard = None
    mode = "Isaac Sim 脚本示范"
    if args.record is not None:
        if args.headless or args.record < 1:
            parser.error("--record requires an interactive desktop and a positive N")
        from common.manual import keyboard, require_terminal
        require_terminal()
        c["demos"] = args.record
        out = out / datetime.now().strftime("human_%Y%m%d_%H%M%S_%f")
        mode = "Isaac Sim 真人键盘"
    if not (c["demos"] >= 1 and 0 < c["contact_n"] < c["max_force_n"]
            and 0 < c["target_deg"] < 35 and 1 <= c["sample_steps"] <= 25):
        parser.error("请检查示范次数、接触门限、角度和采样步长")
    with Session(attach=args.attach, headless=args.headless, arm_position=c["start_m"]) as sim:
        sessions = replay(sim, c, keyboard)
    raw, phases, keys, summary = [], [], [], []
    for name, rows in sessions.items():
        marks = landmarks(rows, c)
        raw.extend(rows)
        for i, r in enumerate(rows):
            stage = ("对准中", "接近", "夹持与旋拧", "回拧达标")[np.searchsorted(marks[1:4], i, side="right")]
            phases.append({**r, "stage": stage, "event": EVENTS[marks.index(i)] if i in marks else ""})
        keys.extend(dict(**rows[i], event=event) for i, event in zip(marks, EVENTS))
        t = np.array([r["t_s"] for r in rows])
        errors = {}
        for field in ("x_mm", "gap_mm", "angle_deg", "force_n"):
            x = np.array([r[field] for r in rows])
            fit = np.interp(t, t[marks], x[marks])
            errors["rmse_"+field] = np.sqrt(np.mean((x-fit)**2))
        summary.append(dict(demo=name, frames=len(rows), seconds=t[-1]-t[0], align_s=t[marks[1]],
                            contact_s=t[marks[2]], seated_s=t[marks[3]], peak_n=max(r["force_n"] for r in rows),
                            final_progress_deg=rows[-1]["progress_deg"], final_state=rows[-1]["bulb_state"],
                            **errors))

    for file, data in [("raw", raw), ("entities", entities()), ("phases", phases),
                       ("keyframes", keys), ("summary", summary)]:
        save_csv(out / (file+".csv"), data)
    name = next(iter(sessions))
    rows = sessions[name]
    marks = landmarks(rows, c)
    times = np.array([r["t_s"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, layout="constrained")
    for ax, (field, label) in zip(axes.flat, [
        ("x_mm", "横向偏差 (mm)"), ("gap_mm", "到工作高度的偏差 (mm)"),
        ("force_n", "接触力 (N)"), ("angle_deg", "回拧角度 (°)")]):
        xs = np.array([r[field] for r in rows])
        ax.plot(times, xs, color="#086c80", lw=2, label="全轨迹")
        ax.plot(times[marks], xs[marks], "o--", color="#ca5724", ms=5, label="关键帧插值")
        for k in marks[1:-1]:
            ax.axvline(times[k], color="#889bab", lw=.9, ls=":")
        ax.grid(axis="y")
        ax.set_title(label, loc="left")
    axes[0,0].legend(fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("仿真时间 (s)")
    fig.suptitle(f"{name}　竖线依次表示对准、接触和旋紧")
    fig.savefig(out / "stages.png")
    plt.close(fig)
    ratio = 1 - len(keys)/len(raw)
    mean = lambda k: np.mean([r[k] for r in summary])
    report(out, title="实验 9.1　示教数据的采集与阶段解析", config={**c,"source":mode},
           headless=args.headless, note=f"{mode}。通过 ROS 2 读取 TCP、夹持力和灯泡旋合角，先松后紧。"
           "旋紧节点按回拧角门限判定，最终锁定状态以 summary.csv 为准。图像点与同步噪声为侧视投影模型。",
           metrics={"轨迹数":len(summary),"采样帧":len(raw),"关键帧":len(keys),"帧数减少":f"{ratio:.1%}"},
           headers=["示范","帧数","对准 (s)","接触 (s)","旋紧 (s)","峰值 (N)","力重建误差 (N)","末态"],
           rows=[[r["demo"],r["frames"],*[f"{r[k]:.2f}" for k in
                  ("align_s","contact_s","seated_s","peak_n","rmse_force_n")],r["final_state"]] for r in summary],
           figures=[("stages.png","同一示范的连续记录与五个关键状态")],
           analysis=f'每条轨迹保留起点、对准、接触、旋紧和结束。线性插值后，各轨迹的力均方根误差平均为 '
                    f'{mean("rmse_force_n"):.2f} N，角度均方根误差平均为 {mean("rmse_angle_deg"):.2f}°。'
                    "关键状态适合描述动作次序，全轨迹可检查停顿、回退和短时力峰。")


if __name__ == "__main__":
    main()
