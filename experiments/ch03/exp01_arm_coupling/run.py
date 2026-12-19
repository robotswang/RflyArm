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
from sensor_msgs.msg import JointState
from experiments.ch02.common.vehicle import mass_model, ARM
from rflyarm.core.robot_spec import ALLOCATION_MATRIX
from common.flight import prepare, state

NAMES=[f"arm_joint{i}" for i in (1,2,3,5,6)]


def predict(q):
    model=mass_model(q)
    return model["com"][1], model["mass"]*9.81*model["com"][1]


def record(sim,t):
    y,vy,roll,thrust,clipped=state(sim)
    joints=sim.data["/joint_states"]
    values=dict(zip(joints.name,joints.position))
    q=np.array([values[name] for name in NAMES])
    com,torque=predict(q)
    motor=float((np.asarray(ALLOCATION_MATRIX)@thrust)[3])
    return dict(t_s=t,base_y_m=y,base_vy_mps=vy,roll_deg=roll,com_y_mm=com*1000,
                tcp_y_m=ARM.forward(q).y, model_nm=torque,rotor_nm=motor,saturated=int(clipped),
                **dict(zip(NAMES,q)))


def main():
    parser=argparse.ArgumentParser(description="Static coupling prediction vs ROS rotor response")
    add_session_arguments(parser)
    args=parser.parse_args()
    cfg=load_config(HERE)
    q=np.array(cfg["target_rad"],dtype=float)
    before=predict(np.zeros(5))
    after=predict(q)
    rows=[]
    with Session(attach=args.attach,headless=args.headless) as sim:
        dt=prepare(sim,cfg)
        pub=sim.node.create_publisher(JointState,"/joint_command",10)
        sim.pubs["/joint_command"]=pub
        sim._wait(lambda:pub.get_subscription_count()>0,8,"joint subscriber")
        n=cfg["samples"]
        ticks=cfg["sample_steps"]
        for i in range(-cfg["lead_samples"],n):
            if i==0:
                cmd=JointState()
                cmd.header.stamp=sim.data["/drone/pose"].header.stamp
                cmd.name=NAMES
                cmd.position=q.tolist()
                sim.publish("/joint_command",cmd)
            sim.step(ticks)
            rows.append(record(sim,(i+1)*ticks*dt))
    out=HERE/"outputs"
    if max(r["tcp_y_m"] for r in rows)-rows[0]["tcp_y_m"]<.01:
        raise RuntimeError("Arm failed to extend")
    save_csv(out/"response.csv",rows)
    def change(key):
        k=cfg["mean_window"]
        return np.mean([r[key] for r in rows[-k:]])-np.mean([r[key] for r in rows[:k]])
    predicted=after[1]-before[1]
    measured=change("rotor_nm")
    shifts=(after[0]-before[0])*1000
    actual=change("com_y_mm")
    save_csv(out/"comparison.csv",[dict(predicted_com_shift_mm=shifts,fk_shift_mm=actual,
                static_change_nm=predicted,measured_change_nm=measured,residual_nm=measured-predicted)])
    fig,axs=plt.subplots(1,3,figsize=(13,4.1),layout="constrained")
    for ax,keys,labels,unit in zip(axs,[["com_y_mm"],["model_nm","rotor_nm"],["roll_deg"]],
        [["关节反馈重建"],["静态预测","旋翼分配"],["基座横滚"]],["横向质心 (mm)","补偿力矩 (N·m)","横滚角 (°)"]):
        for key,label in zip(keys,labels):
            ax.plot([r["t_s"] for r in rows],[r[key] for r in rows],lw=2,label=label)
        ax.axvline(0,color="#789",ls="--")
        ax.grid(True)
        ax.set(xlabel="相对伸臂时刻 (s)",ylabel=unit)
        ax.legend()
    fig.savefig(out/"coupling.png",dpi=150)
    plt.close(fig)
    report(out,title="实验 3.1　浮动基座耦合模型的验证",config=cfg,headless=args.headless,
           metrics={"预测质心偏移":f"{shifts:.2f} mm","关节反馈重建":f"{actual:.2f} mm",
                    "补偿力矩差值误差":f"{measured-predicted:+.3f} N·m",
                    "最大横滚角幅值":f'{max(abs(r["roll_deg"]) for r in rows):.2f}°'},
           note="前向模型取自第 2 章的 URDF 质量树。基座姿态、关节、六桨推力来自 Isaac Sim 的 ROS 2 反馈。",
           analysis=f"相对缩臂基线，预测横滚补偿力矩增加 {predicted:.3f} N·m，六桨实测推力换算增量为 {measured:.3f} N·m。"
                    "质心来自关节角与同一质量模型，独立比较量是旋翼力矩。差异包含跟踪误差、臂加速度、倾角与闭环瞬态。"
                    "将臂质量集中在机体中心会丢掉力臂，低估差动推力并高估悬停余量。",
           figures=[("coupling.png","伸臂命令前后，虚线表示发出关节指令的时刻")],
           headers=["增量","预计算","仿真反馈换算","反馈减预测"],
           rows=[["质心 Y (mm)",f"{shifts:.2f}",f"{actual:.2f}",f"{actual-shifts:+.2f}"],
                 ["横滚补偿 (N·m)",f"{predicted:.3f}",f"{measured:.3f}",f"{measured-predicted:+.3f}"]])


if __name__=="__main__":
    main()
