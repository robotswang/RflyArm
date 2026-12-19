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
from common.flight import prepare,send_velocity,state
from controllers import Controller


def rollout(sim, mode, cfg):
    dt=prepare(sim,cfg)*cfg["sample_steps"]
    ctrl=Controller(mode,cfg,dt)
    rows=[]
    for k in range(cfg["samples"]):
        start,end=cfg["gust_ticks"]
        if k in (start,end):
            speed=cfg["wind_mps"] if k==start else 0.
            sim._request("/sim/config",wind_mps=[0.,speed,0.])
        y,v,*_=state(sim)
        cmd,hit=ctrl.command(y-cfg["start_m"][1],v)
        send_velocity(sim,cmd)
        sim.step(cfg["sample_steps"])
        y,v,roll,thrust,sat=state(sim)
        rows.append(dict(method=mode,t_s=(k+1)*dt,wind_mps=cfg["wind_mps"] if start<=k<end else 0.,
                         y_error_m=y-cfg["start_m"][1],vy_mps=v,command_mps=cmd,command_limit=int(hit),
                         roll_deg=roll,thrust_n=thrust.sum(),max_motor_n=thrust.max(),rotor_sat=int(sat)))
    post=rows[end:]
    settled=[abs(r["y_error_m"])<=cfg["band_m"] and abs(r["vy_mps"])<=cfg["band_mps"] for r in post]
    first=next((i for i in range(len(post)-cfg["hold_samples"]+1) if all(settled[i:])),None)
    direction=1 if cfg["wind_mps"]>0 else -1
    return rows,dict(method=mode,peak_mm=1000*max(abs(r["y_error_m"]) for r in rows),
                     overshoot_mm=1000*max(0.,max(-direction*r["y_error_m"] for r in post)),
                     settling_s=round((first+1)*dt,3) if first is not None else "",
                     mean_thrust_n=np.mean([r["thrust_n"] for r in rows]),
                     max_motor_n=max(r["max_motor_n"] for r in rows),
                     command_limited=sum(r["command_limit"] for r in rows),
                     rotor_saturated=sum(r["rotor_sat"] for r in rows))


def main():
    p=argparse.ArgumentParser(description="PID/LQR/constrained MPC under a shared lateral gust")
    add_session_arguments(p)
    args=p.parse_args()
    cfg=load_config(HERE)
    a,b=cfg["gust_ticks"]
    if not (0<=a<b<cfg["samples"] and 0<cfg["command_limit_mps"]<=1 and 0<cfg["hold_samples"]<=cfg["samples"]-b
            and 1<=cfg["sample_steps"]<=50 and cfg["horizon"]>0 and cfg["wind_mps"]!=0):
        p.error("Invalid wind, periods or control constraints")
    out=HERE/"outputs"
    series,stats=[],[]
    with Session(attach=args.attach,headless=args.headless) as sim:
        for mode in ("PID","LQR","MPC"):
            path,row=rollout(sim,mode,cfg)
            series.extend(path)
            stats.append(row)
    save_csv(out/"trajectory.csv",series)
    save_csv(out/"metrics.csv",stats)
    fig,axes=plt.subplots(3,1,figsize=(10,8),layout="constrained",sharex=True)
    dt=series[0]["t_s"]
    for ax,key,label in zip(axes,["y_error_m","command_mps","thrust_n"],["横向偏差 (m)","速度指令 (m/s)","六桨总推力 (N)"]):
        ax.axvspan(a*dt,b*dt,color="#bccddd",alpha=.38,label="阵风时段")
        for row in stats:
            subset=[r for r in series if r["method"]==row["method"]]
            ax.plot([r["t_s"] for r in subset],[r[key] for r in subset],label=row["method"])
        ax.grid(True)
        ax.set_ylabel(label)
    axes[0].legend(ncol=4)
    axes[-1].set_xlabel("仿真时间 (s)")
    fig.savefig(out/"gust.png",dpi=150)
    plt.close(fig)
    best=min(stats,key=lambda r:r["peak_mm"])
    saturated=sum(r["rotor_saturated"] for r in stats)
    report(out,title="实验 3.2　三类基础控制器的对比",config=cfg,headless=args.headless,
           metrics={"阵风":f'{cfg["wind_mps"]} m/s',"最小峰值偏差":f'{best["peak_mm"]:.1f} mm',
                    "对应控制器":best["method"],"旋翼饱和采样数":saturated},
           note="Isaac Sim 中复用同一速度内环，仅替换 Y 向位置外环。三组从相同种子和起点重新启动。速度限幅与实际单桨饱和分开记录。",
           analysis=f"本批 {best['method']} 的峰值偏差最小。反向超调取撤风后越过目标的最大距离。调节时间从撤风算起，"
                    "直到偏差和速度进入容差并保持到记录结束。PID 采用积分限幅保护，LQR 先算反馈再限幅，"
                    "MPC 在有限时域内逐步约束速度，不能直接保证旋翼不饱和。"
                    +("本批没有观测到单桨饱和，不能据此断言饱和条件下谁更可靠。" if not saturated else "需结合饱和持续时间和恢复情况判断。"),
           figures=[("gust.png","相同阵风下的闭环响应")],
           headers=["外环","峰值 (mm)","反向超调 (mm)","调节 (s)","平均总推力 (N)","单桨峰值 (N)","指令限幅 / 桨饱和"],
           rows=[[r["method"],f'{r["peak_mm"]:.1f}',f'{r["overshoot_mm"]:.1f}',r["settling_s"] or "未收敛",
                  f'{r["mean_thrust_n"]:.2f}',f'{r["max_motor_n"]:.2f}',f'{r["command_limited"]} / {r["rotor_saturated"]}'] for r in stats])


if __name__=="__main__":
    main()
