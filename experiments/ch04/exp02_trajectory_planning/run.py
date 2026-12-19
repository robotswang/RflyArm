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
from time import perf_counter
import numpy as np
from matplotlib.patches import Rectangle
from tracking import launch, follow
from planning import esdf, optimize, rrt, sample, split_at


def draw(out, paths, boxes, stop, cfg, rows):
    actual=np.array([[r["actual_m_"+a] for a in "xyz"] for r in rows])
    seconds=[r["t_s"] for r in rows]
    fig,axes=plt.subplots(2,2,figsize=(13,8.4),layout="constrained")
    colors=["#126b86","#c85623"]
    for ax,k,axis in zip(axes[0],(1,2),("Y","Z")):
        for i,(center,half) in enumerate(boxes):
            a,b=center-half,center+half
            temp=i==len(boxes)-1
            ax.add_patch(Rectangle((a[0],a[k]),b[0]-a[0],b[k]-a[k],
                                    color="#d97742" if temp else "#657e8b",alpha=.45))
        for (name,knots,trace),color in zip(paths,colors):
            ax.plot(knots[:,0],knots[:,k],"o:",lw=1.2,color=color,ms=4)
            ax.plot(trace[:,1],trace[:,1+k],lw=2.2,color=color,label=name)
        ax.plot(actual[:,0],actual[:,k],"--",color="#174f37",lw=1.6,label="仿真飞行")
        ax.scatter(*stop[[0,k]],s=100,marker="*",color="#1a2729",label="悬停检查点",zorder=5)
        ax.set(xlim=(0,cfg["room_m"][0]),ylim=(0,cfg["room_m"][k]),
               xlabel="X (m)",ylabel=f"{axis} (m)",title=f"室内路径 · X{axis} 投影")
        ax.legend(loc="upper left",ncols=3,fontsize=8)
    tr=paths[1][-1]
    axes[1,0].plot(seconds,[r["clearance_m"] for r in rows],color="#174f37",label="仿真飞行采样净距")
    axes[1,0].plot(seconds,[r["error_m"] for r in rows],color="#933f74",label="跟踪误差")
    for ax in axes[1]:
        ax.grid(True)
        ax.set_xlabel("飞行时间 (s)")
    axes[1,0].plot(tr[:,0],tr[:,8],lw=2,label="新段规划净距")
    axes[1,0].plot(tr[:,0],tr[:,9],lw=1.5,label="新段走廊半径")
    axes[1,0].set(ylabel="距离 (m)",title="仿真飞行全程与更新段的空间约束")
    for col,key,label in [(4,"speed_mps","速度"),(5,"accel_mps2","加速度"),(6,"thrust_n","推力"),(7,"tilt_deg","倾角")]:
        axes[1,1].plot(tr[:,0],tr[:,col]/cfg[key],label=label)
    for key,label in [("speed_mps","实测速度"),("tilt_deg","实测倾角"),("thrust_n","实测推力")]:
        axes[1,1].plot(seconds,[r[key]/cfg[key] for r in rows],ls="--",label=label)
    axes[1,1].axhline(1.,color="#a84816",ls="--")
    axes[1,1].set(ylabel="实际值 / 限值",title="新段计划与仿真飞行全程的约束占用")
    for ax in axes[1]:
        ax.legend(ncols=2)
    fig.savefig(out/"trajectory.png",dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description="Chapter 4.2 RRT, ESDF and constrained trajectory")
    add_session_arguments(parser)
    args=parser.parse_args()
    cfg=load_config(HERE)
    out=HERE/"outputs"
    start=np.array(cfg["start_m"],float)
    goal=np.array(cfg["socket_approach_m"],float)
    boxes=np.asarray(cfg["boxes_m"],float)
    if min(cfg[k] for k in ("speed_mps","accel_mps2","radius_m","sample_s","resolution_m","mass_kg"))<=0:
        parser.error("All physical scales must be positive")
    if not (0<cfg["stop_fraction"]<1 and 0<cfg["obstacle_fraction"]<1
            and 1<=cfg["control_steps"]<=40 and cfg["settle_timeout_s"]>0):
        parser.error("Invalid stop, obstacle or timing")
    original,n1=rrt(start,goal,boxes,cfg,cfg["seed"])
    prefix,suffix=split_at(original,cfg["stop_fraction"])
    first=sample(optimize(prefix,boxes,cfg),boxes,cfg)
    remaining=sample(optimize(suffix,boxes,cfg),boxes,cfg,first[-1,0])
    planned=np.vstack([first,remaining[1:]])
    rows=[]
    with Session(attach=args.attach,headless=args.headless,
                 view=([-.35,-5.,7.25],[-1.5,0.,6.35])) as sim:
        origin=launch(sim,cfg,start,goal)
        measured=follow(sim,cfg,origin,first,boxes,"approach",rows)
        stop_s=rows[-1]["t_s"]
        # Add the forbidden volume to the planning map at the measured stop.
        index=int(cfg["obstacle_fraction"]*(len(remaining)-1))
        center=remaining[index,1:4]
        new=np.concatenate([boxes,[[center,cfg["temporary_half_m"]]]])
        old_clearance=esdf(remaining[:,1:4],new,np.array(cfg["room_m"])).min()-cfg["radius_m"]
        if old_clearance>=0 or first[-1,4]>1.e-7:
            raise RuntimeError("Stop or obstruction condition missing")
        clock=perf_counter()
        alternative,n2=rrt(measured,goal,new,cfg,cfg["seed"]+1)
        next_plan=optimize(alternative,new,cfg)
        replacement=sample(next_plan,new,cfg,stop_s)
        ms=(perf_counter()-clock)*1000
        follow(sim,cfg,origin,replacement,new,"detour",rows)
    save_csv(out/"flight.csv",rows)
    paths=[("原计划",np.vstack([prefix,suffix[1:]]),planned),
           ("重规划后段",alternative,replacement)]
    details=[]
    points=[]
    summary=[]
    columns=("t_s","x_m","y_m","z_m","speed_mps","accel_mps2","thrust_n","tilt_deg","clearance_m","tube_m")
    for name,path,tr in paths:
        if (not np.all(np.isfinite(tr)) or np.min(tr[:,8])<=0
                or np.any(np.max(tr[:,4:8],axis=0)>np.array([cfg[k] for k in columns[4:8]])+1.e-7)
                or not np.allclose(tr[[0,-1],1:4],[path[0],goal])):
            raise AssertionError("Path or dynamics check failed")
        details.extend(dict(plan=name,**dict(zip(columns,row))) for row in tr)
        points.extend(dict(plan=name,knot=i,x_m=x,y_m=y,z_m=z) for i,(x,y,z) in enumerate(path))
        length=np.linalg.norm(np.diff(tr[:,1:4],axis=0),axis=1).sum()
        summary.append([name,len(path),f"{length:.2f}",f"{tr[-1,0]-tr[0,0]:.2f}",f"{tr[:,8].min():.3f}",
                        f"{tr[:,6].max():.1f}",f"{tr[:,7].max():.1f}"])
    save_csv(out/"trajectory.csv",details)
    save_csv(out/"knots.csv",points)
    save_csv(out/"event.csv",[dict(stop_s=stop_s,planned_stop_s=first[-1,0],
             stop_x_m=measured[0],stop_y_m=measured[1],stop_z_m=measured[2],
             stop_error_m=np.linalg.norm(measured-prefix[-1]),
             obstacle_x=center[0],obstacle_y=center[1],obstacle_z=center[2],
             original_nodes=n1,new_nodes=n2,blocked_clearance_m=old_clearance,revision_ms=ms)])
    draw(out,paths,new,measured,cfg,rows)
    rmse=np.sqrt(np.mean([r["error_m"]**2 for r in rows]))
    min_clearance=min(r["clearance_m"] for r in rows)
    terminal=rows[-1]["error_m"]
    for phase,name in (("approach","仿真飞行前段"),("detour","仿真飞行后段")):
        part=[r for r in rows if r["phase"]==phase]
        pos=np.array([[r["before_m_"+a] for a in "xyz"] for r in part]+[
                      [part[-1]["actual_m_"+a] for a in "xyz"]])
        length=np.linalg.norm(np.diff(pos,axis=0),axis=1).sum()
        summary.append([name,"—",f"{length:.2f}",f'{part[-1]["phase_time_s"]:.2f}',
                        f'{min(r["clearance_m"] for r in part):.3f}',
                        f'{max(r["thrust_n"] for r in part):.1f}',f'{max(r["tilt_deg"] for r in part):.1f}'])
    verdict="全部采样点保有正净距" if min_clearance>0 else "出现规划包络侵入"
    report(out,title="实验 4.2　从路径到轨迹的规划链路",config=cfg,
           metrics={"原路遇障净距":f"{old_clearance:.2f} m","仿真飞行最小净距":f"{min_clearance:.3f} m",
                    "跟踪 RMSE":f"{rmse*100:.2f} cm","终点误差":f"{terminal*100:.2f} cm"},
           note="Isaac Sim / ROS 2 实际飞行反馈。障碍是规划层的禁飞箱体，未写入物理场景。"
                "净距按球形包络在控制周期采样。投影相交不代表三维碰撞。",
           analysis=f"仿真飞行至 {stop_s:.2f} s 时检测到原路线被封堵。从实测位置重规划用时 {ms:.1f} ms。"
                    f"飞行 {rows[-1]['t_s']:.2f} s 到达灯座下方，{verdict}。"
                    "原计划含全程，重规划仅含新后段。折线先经五次曲线限速和平滑，再用实测位置和速度反馈修正。"
                    "规划的动力学界只约束参考轨迹，仿真测量值需另行核对。",
           figures=[("trajectory.png","原计划、禁飞箱体（橙色）、重规划后段与仿真飞行对照")],headless=args.headless,
           headers=["方案","折点数","弧长 (m)","时间 (s)","最小净距 (m)","峰值推力 (N)","峰值倾角 (°)"],rows=summary)
    if min_clearance<=0:
        raise RuntimeError("Measured flight entered the inflated planning obstacles")


if __name__=="__main__":
    main()
