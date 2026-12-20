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
from wall import robot_mass, run_case


def main():
    parser = argparse.ArgumentParser(description="Ceiling approach, load transfer and recovery")
    add_session_arguments(parser)
    args = parser.parse_args()
    cfg = load_config(HERE)
    cfg["mass_kg"] = robot_mass()
    if (not 0 < cfg["support_fraction"] < 1 or not 0 <= cfg["leak_factor"] < 1
            or not .004 <= cfg["dt_s"] <= .06 or cfg["proof_factor"] < 1
            or any(value <= 0 for key,value in cfg.items() if key not in ("wall_gain","leak_factor"))):
        parser.error("Invalid wall dynamics or transfer parameters")
    out = HERE / "outputs"
    weight = 9.81*cfg["mass_kg"]
    load = cfg["support_fraction"]*weight
    proof = cfg["proof_factor"]*load
    logs, events, summary = [], [], []
    labels = {"nominal":"正常密封", "leak":"模拟漏气"}
    fig, axes = plt.subplots(2, 2, figsize=(12,7), layout="constrained")
    with Session(attach=args.attach, headless=args.headless, arm_position=[-.35,-.1,7.3]) as sim:
        results = []
        for name, seal in [("nominal",1.), ("leak",cfg["leak_factor"])]:
            try:
                results.append((name, *run_case(sim,cfg,name,seal)))
            finally:
                # Do not leave the virtual suction force on an attached simulator.
                if sim.attach:
                    sim._request("/sim/config", external_force_n=[0., 0., 0.])
    for (name,samples,marks),color in zip(results, ["#086c80","#cf5c28"]):
        logs.extend(samples)
        events.extend(marks)
        hover = [r for r in samples if r["phase"]=="hover" and r["t_s"]>=.9]
        held = [r["net_support_n"] for r in samples if r["phase"]=="hold"]
        phases = [m["phase"] for m in marks]
        if not (phases[-2:]==["retreat","done"] and phases.index("vent")<phases.index("retreat")):
            raise RuntimeError("Recovery sequence incomplete")
        if any(r["load_target_n"] > 0 and not r["proof_passed"] for r in samples):
            raise RuntimeError("Load before seal confirmation")
        if held and phases.index("unload") > phases.index("vent"):
            raise RuntimeError("Seal released under load")
        summary.append(dict(case=name, rotor_hover_n=np.mean([r["rotor_n"] for r in hover]),
                            actuator_done=max(r["lock_done"] for r in samples),
                            seal_confirmed=max(r["proof_passed"] for r in samples),
                            peak_vacuum_force_n=max(r["vacuum_force_n"] for r in samples),
                            hold_n=np.mean(held) if held else 0., contact_peak_n=max(r["reaction_n"] for r in samples),
                            exit_reason=next(m["reason"] for m in marks if m["phase"]=="vent"),
                            final_gap_mm=samples[-1]["gap_mm"]))
        for ax, (key,unit) in zip(axes.flat,[("gap_mm","吸盘间隙 (mm)"), ("rotor_n","实测六桨总推力 (N)"),
                                           ("vacuum_force_n","压差产生的吸力 (N)"),("net_support_n","顶壁净支撑力 (N)")]):
            ax.plot([r["t_s"] for r in samples],[r[key] for r in samples], color=color,
                    ls="-" if name=="nominal" else "--", lw=2, label=labels[name])
            ax.set(xlabel="时间 (s)", ylabel=unit)
            ax.grid(True)
    for ax,value,label in [(axes[0,1],weight,"理论悬停值"),(axes[1,0],proof,"确认下限"),(axes[1,1],load,"支撑目标")]:
        ax.axhline(value,label=label,color="#405064",ls=":")
    for ax in axes.flat:
        ax.legend(fontsize=9,loc="best")
    save_csv(out/"telemetry.csv",logs)
    save_csv(out/"events.csv",events)
    save_csv(out/"comparison.csv",summary)
    fig.savefig(out/"support.png",dpi=155)
    plt.close(fig)
    a,b = summary
    table = [[labels[r["case"]], "已完成" if r["actuator_done"] else "未完成",
              "通过" if r["seal_confirmed"] else "未通过", f'{r["peak_vacuum_force_n"]:.2f}',
              f'{r["hold_n"]:.2f}', f'{r["final_gap_mm"]:.1f}'] for r in summary]
    report(out,title="实验 5.2　近壁悬停与附着流程",config=cfg,headless=args.headless,
           metrics={"模型总质量":f'{cfg["mass_kg"]:.3f} kg',"理论悬停":f"{weight:.2f} N",
                    "近壁悬停":f'{a["rotor_hover_n"]:.2f} N',"支撑目标":f"{load:.2f} N"},
           analysis=f"近壁悬停实测推力相对理论重力的偏差为 {a['rotor_hover_n']-weight:+.2f} N。"
                    f"锁止动作完成后，压差产生的吸力至少要达到 {proof:.2f} N 并维持 {cfg['proof_duration_s']:g} s，"
                    f"期间还要保持接触和对中。漏气组峰值吸力为 {b['peak_vacuum_force_n']:.2f} N，"
                    f"该组{'通过确认' if b['seal_confirmed'] else '未确认支撑，禁止转移载荷'}。"
                    "支撑按吸力减接触反力计算。承重后先恢复旋翼升力、检查卸载，再通气释放和后撤。",
           note="Isaac Sim 实测位移、速度及六桨推力。气动、吸盘压力和接触反力由上层计算，通过 ROS 2 外力接口作用于机体质心。场景不含实体吸盘或吸附关节。",
           figures=[("support.png","顶壁接近、吸附、卸载及撤离 · 两组仅改变密封系数")],
           headers=["工况","锁止动作","支撑确认","峰值吸力 (N)","保持段净支撑 (N)","退出间隙 (mm)"], rows=table)


if __name__ == "__main__":
    main()
