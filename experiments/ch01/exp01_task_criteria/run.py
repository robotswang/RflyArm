from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import bootstrap
if __name__ == "__main__":
    bootstrap(__file__)
from common.lab import save_csv, report, plt, load_config

import argparse
import csv
import math


def classify(rows, threshold, minimum_change):
    # A measured load and a visible change are the physical evidence.
    loaded = [r for r in rows if r["force_n"] is not None and r["force_n"] >= threshold]
    physical = any(abs(r["change"]) >= minimum_change for r in loaded)
    feedback = any(r["action"] != r["without_feedback"] for r in loaded)
    return physical, feedback, physical and feedback


def read_trace(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty trace in {path}")
    times = [float(r["t_s"]) for r in rows]
    if not all(map(math.isfinite, times)) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError(f"Expected strictly increasing time in {path}")
    return rows


def tasks(cfg, inspection, contact):
    traces = {}
    survey = []
    for r in read_trace(inspection):
        distance = float(r["distance_m"])
        if not math.isfinite(distance) or distance < 0 or int(r["arm_commands"]) != 0:
            raise ValueError(f"Invalid passive inspection in {inspection}")
        survey.append(dict(t_s=float(r["t_s"]), force_n=None, change=None, action=r["task_output"],
                           without_feedback="record_position", observation=r["target"],
                           distance_m=distance))
    traces["航拍巡检"] = survey
    press=[]
    depth=-cfg["clearance_mm"]
    retreat=False
    for i in range(cfg["steps"]):
        travel=max(0.,depth)
        force=travel*cfg["button_n_per_mm"]
        retreat=retreat or force>=cfg["switch_n"]
        press.append(dict(t_s=i*.05,force_n=force,change=travel,action="release" if retreat else "press",
                          without_feedback="press",observation="on" if force>=cfg["switch_n"] else "off"))
        if retreat and depth<0: break
        depth+=(-1 if retreat else 1)*cfg["press_mm_per_s"]*.05
    traces["按按钮"]=press
    lamp = []
    src = read_trace(contact)
    initial = float(src[0]["progress_deg"])
    for r in src:
        force = float(r["force_n"])
        angle = initial - float(r["progress_deg"])
        if not math.isfinite(force) or force < 0 or not math.isfinite(angle):
            raise ValueError(f"Invalid contact measurement in {contact}")
        lamp.append(dict(t_s=float(r["t_s"]), force_n=force, change=angle, action=r["next_action"],
                         without_feedback="continue", observation=r["stage"]))
    traces["换灯操作"] = lamp
    return traces


def main():
    parser = argparse.ArgumentParser(description="Physical effects and action feedback")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--contact", type=Path, help="Override the lamp trace with a 1.2 contact.csv")
    args = parser.parse_args()
    cfg = load_config(HERE)
    if min(cfg.values()) <= 0:
        parser.error("All parameters must be positive")
    recent = HERE.parent / "exp02_feedback_loop" / "outputs"
    use_recent = all((recent / name).is_file() for name in ("inspection.csv", "contact.csv"))
    folder = recent if use_recent else HERE / "samples"
    inspection = folder / "inspection.csv"
    contact = args.contact or folder / "contact.csv"
    groups = tasks(cfg, inspection, contact)
    source = "实验 1.2 输出" if use_recent else "随附的 1.2 样本"
    sources = [source, "弹簧开关模型", "指定接触记录" if args.contact else source]
    cfg.update(inspection=inspection.relative_to(HERE.parent).as_posix(),
               contact=str(args.contact) if args.contact else contact.relative_to(HERE.parent).as_posix())
    out = HERE / "outputs"
    summary, records = [], []
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2), layout="constrained")
    for ax, (name, rows), unit, origin in zip(axes, groups.items(), ["", "行程 mm", "角度 °"], sources):
        minimum = cfg["min_angle_deg"] if name == "换灯操作" else 1e-6
        effect, feedback, both = classify(rows, cfg["min_force_n"], minimum)
        peak = max((r["force_n"] for r in rows if r["force_n"] is not None), default=None)
        summary.append(dict(task=name, source=origin, physical=effect, feedback=feedback,
                            embodied=both, max_force_n=peak))
        records.extend(dict(task=name, source=origin, unit=unit, distance_m=r.get("distance_m"),
                            **{k: r[k] for k in ("t_s", "force_n", "change", "action",
                                                "without_feedback", "observation")}) for r in rows)
        t = [r["t_s"] for r in rows]
        if name == "航拍巡检":
            ax.plot(t, [r["distance_m"] for r in rows], "o-", label="灯座距离 (m)", color="#106f81")
            ax.set_ylim(bottom=0)
        else:
            ax.plot(t, [r["force_n"] for r in rows], label="接触力 (N)", color="#106f81", lw=2)
            ax.plot(t, [r["change"] for r in rows], label=unit, color="#e67935", lw=2, ls="--")
            switch = next((r["t_s"] for r in rows if r["action"] != r["without_feedback"]), None)
            if switch is not None:
                ax.axvline(switch, color="#6944a2", ls=":", label="反馈改变动作")
        ax.set(title=name, xlabel="时间 (s)")
        ax.legend(fontsize=9)
        ax.grid(True)
    save_csv(out / "observations.csv", records)
    save_csv(out / "decisions.csv", summary)
    fig.savefig(out / "tasks.png", dpi=145)
    plt.close(fig)

    def fmt(value):
        return "是" if value else "否"

    survey = groups["航拍巡检"]
    lamp = groups["换灯操作"]
    report(out, title="实验 1.1　空中具身任务的判定", config=cfg, headless=args.headless,
           metrics={"对比任务":len(groups), "满足两项判据":sum(r["embodied"] for r in summary),
                    "接触阈值":f'{cfg["min_force_n"]} N', "换灯数据":sources[2]},
           note="巡检和换灯读取 Isaac Sim 与 ROS 2 记录。巡检用理想距离观测，未采集接触力。按钮为独立的弹簧开关教学模型。",
           analysis=f"巡检的 {len(survey)} 帧记录只输出位置信息，机械臂指令数为零。没有操作对象和作用反馈，故不满足判据。"
                    "按钮模型根据反力决定何时回撤。换灯根据夹持结果决定是否旋拧，"
                    f"本次 {len(lamp)} 帧中最大角度变化为 {max(abs(r['change']) for r in lamp):.2f}°。"
                    "判定分别核对受力时的物体变化与接触导致的指令切换。未观测到相应证据时，该项记为否。",
           figures=[("tasks.png","巡检距离、按钮行程与灯泡旋转角度")],
           headers=["任务","数据来源","物理作用","反馈调节","满足两项","峰值 (N)"],
           rows=[[r["task"], r["source"], fmt(r["physical"]), fmt(r["feedback"]), fmt(r["embodied"]),
                  "未测" if r["max_force_n"] is None else f'{r["max_force_n"]:.1f}'] for r in summary])


if __name__ == "__main__":
    main()
