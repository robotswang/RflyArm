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
import math
import numpy as np
from std_msgs.msg import Float64, Float64MultiArray


def measure(sim, status, stage):
    frame=sim.samples[-1]
    if frame["step"]!=status["step"] or frame["episode_id"]!=status["episode_id"]:
        raise RuntimeError("Contact and pose samples are not synchronized")
    hits=[p for p in frame["contacts"] if any("gripper" in a.lower() for a in p["actors"])
          and any(a.endswith("/target_bulb/Bulb") for a in p["actors"])]
    moment=sim.data["/gripper/wrench"].wrench.torque
    pose=sim.data["/drone/pose"].pose.position
    return dict(t_s=status["step"]*status["dt"],stage=stage,force_n=sum(p["normal_force_n"] for p in hits),
                torque_nm=math.hypot(moment.x,moment.y,moment.z),
                slip_m_s=max((p["slip_m_s"] for p in hits if p["slip_m_s"] is not None),default=""),
                progress_deg=float(sim.data["/task/states"]["progress_deg"]),
                base_z_m=pose.z, next_action="continue")


def inspect(sim, cfg):
    status=sim.reset(seed=cfg["seed"],initial_pose=[*cfg["start_m"],0.,0.,0.,1.])
    rows=[]
    for _ in range(cfg["inspect_samples"]):
        status=sim.step(cfg["sample_steps"])
        p=sim.data["/drone/pose"].pose.position
        obj=next(x for x in sim.data["/ground_truth/objects"]["objects"] if x["id"]=="ceiling_socket")
        rows.append(dict(t_s=status["dt"]*status["step"],target=obj["id"],
                         distance_m=math.dist([p.x,p.y,p.z],obj["position_m"]),
                         task_output="record_position",arm_commands=0))
    return rows


def manipulate(sim,cfg):
    status=sim.reset(seed=cfg["seed"],initial_pose=[*cfg["start_m"],0.,0.,0.,1.])
    rows=[]
    def gripper(command):
        sim.publish("/gripper/cmd_position",Float64(data=float(command)))
    def move(target):
        sim.publish("/arm/cmd_ee_pos", Float64MultiArray(data=cfg[target]))
    def advance(stage):
        remaining=round(cfg["duration_s"][stage]/status["dt"])
        while remaining>0:
            steps=min(cfg["sample_steps"],remaining)
            rows.append(measure(sim,sim.step(steps),stage))
            remaining-=steps
            if rows[-1]["force_n"]>cfg["force_limit_n"]:
                rows[-1]["next_action"]="release_overload"
                return False
        return True
    for stage in ("settle","pregrasp","grasp","open","windup","close"):
        if stage in ("open","close"):
            gripper(1 if stage=="open" else -1)
        elif stage!="settle":
            move(stage)
        if not advance(stage):
            break
    if rows[-1]["next_action"]=="release_overload":
        decision="release_overload"
    elif all(r["stage"]=="close" and r["force_n"]>=cfg["contact_n"] for r in rows[-cfg["hold_samples"]:]):
        decision="twist"
        rows[-1]["next_action"]=decision
        move("grasp")
        if not advance("twist"):
            decision="release_overload"
    else:
        decision="release_no_contact"
        rows[-1]["next_action"]=decision
    if decision!="twist":
        gripper(1)
        rows.append(measure(sim,sim.step(cfg["sample_steps"]),"release"))
    return rows,decision


def main():
    p=argparse.ArgumentParser(description="Inspection vs. contact-gated manipulation")
    add_session_arguments(p)
    p.add_argument("--contact-n",type=float,help="Minimum confirmed contact load in N")
    args=p.parse_args()
    cfg=load_config(HERE)
    if args.contact_n is not None:
        cfg["contact_n"]=args.contact_n
    if not (0<cfg["contact_n"]<cfg["force_limit_n"] and 0<cfg["sample_steps"]<=50
            and 1<=cfg["hold_samples"]<=10 and cfg["inspect_samples"]>0):
        p.error("Invalid thresholds or sample counts")
    with Session(attach=args.attach,headless=args.headless,arm_position=cfg["start_m"]) as sim:
        survey=inspect(sim,cfg)
        rows,decision=manipulate(sim,cfg)
    out=HERE/"outputs"
    save_csv(out/"inspection.csv",survey)
    save_csv(out/"contact.csv",rows)
    event=next(r for r in rows if r["next_action"]!="continue")
    decision_name={"twist":"允许旋拧","release_overload":"超力释放","release_no_contact":"未确认接触，释放"}[decision]
    twist=[r for r in rows if r["stage"]=="twist"]
    turn=event["progress_deg"]-twist[-1]["progress_deg"] if twist else 0.
    fig,axs=plt.subplots(1,3,figsize=(13,4.1),layout="constrained")
    axs[0].plot([r["t_s"] for r in survey],[r["distance_m"] for r in survey],color="#177979")
    axs[0].set(title="巡检 · 只记录",ylabel="灯座距离 (m)")
    axs[0].ticklabel_format(useOffset=False)
    for ax,key,label in [(axs[1],"force_n","夹爪法向力 (N)"),(axs[2],"progress_deg","剩余角度 (°)")]:
        ax.plot([r["t_s"] for r in rows],[r[key] for r in rows],lw=2)
        ax.axvline(event["t_s"],ls="--",color="#d4612f",label="接触决策")
        ax.set(title="操作 · "+label,ylabel=label)
    axs[1].axhline(cfg["contact_n"],ls=":",color="#168771",label="接触下限")
    axs[1].legend()
    for ax in axs:
        ax.grid(True)
        ax.set_xlabel("仿真时间 (s)")
    fig.savefig(out/"feedback.png",dpi=150)
    plt.close(fig)
    report(out,title="实验 1.2　同一平台在两类任务下的闭环差异",config=cfg,headless=args.headless,
           metrics={"巡检记录":len(survey),"决策点采样力":f'{event["force_n"]:.1f} N',
                    "操作分支":decision_name,"旋拧增量":f"{turn:.2f}°"},
           note="同一 RflyArm 数字仿真。巡检使用理想目标位姿观测，操作使用锚定基座和灯泡单次旋拧。没有执行完整更换与通电验收。",
           analysis=f"巡检结束于位置记录，未向机械臂发令。操作阶段在 {event['t_s']:.2f} s 首次根据接触判据选择下一步，"
                    f"最终分支为{decision_name}。接触不足时继续执行固定航点可能空转，力过大时继续运动会增大损坏风险。"
                    "观察记录中的下一动作及其触发力值，不能仅凭夹爪到位认定操作成功。",
           figures=[("feedback.png","信息输出与接触反馈对比")],
           headers=["任务","输入","输出","环境反馈影响"],
           rows=[["位置巡检","目标与基座位姿","灯座距离","仅保存记录"],["操作","接触力与剩余角","夹爪及机械臂指令",decision_name]])


if __name__=="__main__":
    main()
