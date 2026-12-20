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
from common.teleop import Slave, manual_display, mapped


def width(cfg,z):
    return cfg["width_mm"] + cfg["slope"]*max(0.,-z)


def outside(cfg,q):
    return abs(q[0])>width(cfg,q[1])+1e-8 or q[1]>cfg["max_depth_mm"]+1e-8


def fixture(cfg,q,proposal):
    # Inset the commanded endpoint. Keep the original envelope for sensing.
    p=proposal.copy()
    p[1]=min(p[1],cfg["max_depth_mm"]-cfg["margin_mm"])
    w=width(cfg,p[1])-cfg["margin_mm"]
    p[0]=np.clip(p[0],-w,w)
    return p,bool(np.any(abs(proposal-p)>1e-8))


class Authority:
    """Local educational state machine. Goal confidence is never an event."""
    def __init__(self,enabled):
        self.mode="manual"
        self.enabled=enabled

    def process(self,event,neutral,inside):
        if not event:
            return ""
        if event=="stop":
            self.mode="halted"
        elif event=="reset" and self.mode=="halted" and neutral:
            self.mode="idle"
        elif event=="manual" and self.mode!="halted" and neutral:
            self.mode="manual"
        elif event=="request" and self.mode=="manual" and self.enabled:
            self.mode="pending"
        elif event=="confirm" and self.mode=="pending" and inside and neutral:
            self.mode="shared"
        else:
            return "rejected"
        return "accepted"


def scenario(k,cfg):
    """The same operator signal and events drive both ablations."""
    dt=cfg["dt_s"]
    times={.20:"request",.30:"confirm",1.60:"stop",1.80:"request",2.06:"reset",
           2.24:"manual",2.44:"request",2.56:"confirm",6.22:"manual"}
    event=next((e for t,e in times.items() if round(t/dt)==k),"")
    t=k*dt
    if .4<=t<2.0:
        u=[.55,.93,0.]
    elif 2.65<=t<6.05:
        u=[-.2,.94,.8]
    else:
        u=[0.,0.,0.]
    return np.asarray(u),event


class Loop:
    def __init__(self,sim,cfg,assisted):
        self.cfg=cfg
        self.slave=Slave(sim,cfg)
        self.state=(self.slave.q,np.zeros(3))
        self.rows=[]
        self.auth=Authority(assisted)

    def tick(self,k,master,event):
        cfg=self.cfg
        q,_=self.state
        manual=mapped(cfg,master)
        result=self.auth.process(event,not np.any(manual),not outside(cfg,q))
        mode=self.auth.mode
        shared=mode=="shared"
        active=mode in ("manual","shared","pending")
        suggestion=np.clip([-4.5*q[0],4.5*(.92-q[1]),manual[2]],-np.array(cfg["max_rate"]),cfg["max_rate"])
        mix=cfg["blend"] if shared else 0.
        cmd=(1-mix)*manual+mix*suggestion
        if not active:
            cmd=np.zeros(3)
        self.state,limited,feedback=self.slave.tick(cmd,active,fixture if shared else None)
        new_q,new_v=self.state
        breach=outside(cfg,new_q)
        if (shared and outside(cfg,self.slave.ref)) or (not active and np.any(cmd)):
            raise RuntimeError("Fixture or stop invariant violated")
        belief=np.exp(-.5*(new_q[0]/4)**2)
        self.rows.append(dict(assisted=int(self.auth.enabled), t_s=(k+1)*cfg["dt_s"],event=event,
                              decision=result,mode=mode,belief=belief,alpha=mix,
                              manual_vx=manual[0],manual_vz=manual[1],manual_omega=manual[2],
                              auto_vx=suggestion[0],auto_vz=suggestion[1],
                              ref_vx=cmd[0],ref_vz=cmd[1],executed_vx=new_v[0],executed_vz=new_v[1],
                              corrected=int(limited),outside=int(breach),**feedback))
        return new_q,mode

    def summary(self):
        return dict(assisted=int(self.auth.enabled),corrections=sum(r["corrected"] for r in self.rows),
                    outside_steps=sum(r["outside"] for r in self.rows),
                    peak_n=max(r["force_n"] for r in self.rows),success=self.rows[-1]["success"],
                    max_angle_deg=max(r["twist_deg"] for r in self.rows),
                    stopped_s=sum(r["mode"]=="halted" for r in self.rows)*self.cfg["dt_s"],
                    rejected=sum(r["decision"]=="rejected" for r in self.rows))


def main():
    p=argparse.ArgumentParser()
    add_session_arguments(p)
    p.add_argument("--manual",action="store_true")
    args=p.parse_args()
    if args.manual and args.headless:
        p.error("manual mode requires a desktop")
    cfg=load_config(HERE)
    if not (0<cfg["blend"]<1 and 0<cfg["width_mm"]<=cfg["contact_band_mm"] and cfg["slope"]>=0
            and cfg["min_press_mm"]<=cfg["max_depth_mm"]<=3 and cfg["duration_s"]>=6.4
            and 0<=cfg["margin_mm"]<min(cfg["width_mm"],cfg["max_depth_mm"]-cfg["min_press_mm"])):
        p.error("Check blend, fixture and duration")
    out=HERE/"outputs"
    with Session(attach=args.attach,headless=args.headless,arm_position=cfg["base_m"]) as sim:
        if args.manual:
            cfg["source"]="keyboard"
            loops=[Loop(sim,cfg,True)]
            manual_display(cfg,"16.2　共享自主与虚拟夹具",loops[0].tick)
            out=out/"manual"
        else:
            cfg["source"]="matched_script"
            loops=[]
            for assisted in (False,True):
                trial=Loop(sim,cfg,assisted)
                for k in range(round(cfg["duration_s"]/cfg["dt_s"])):
                    trial.tick(k,*scenario(k,cfg))
                if not any(r["mode"]=="halted" and r["decision"]=="rejected" for r in trial.rows):
                    raise RuntimeError("No rejected request while stopped")
                if assisted and not any(r["t_s"]>2.7 and r["mode"]=="shared" and r["corrected"] for r in trial.rows):
                    raise RuntimeError("Shared fixture was not exercised")
                loops.append(trial)
    summaries=[trial.summary() for trial in loops]
    logs=[r for trial in loops for r in trial.rows]
    events=[r for r in logs if r["event"]]
    save_csv(out/"trajectory.csv",logs)
    save_csv(out/"metrics.csv",summaries)
    if events:
        save_csv(out/"events.csv",events)
    else:
        (out/"events.csv").write_text(",".join(logs[0])+"\n", encoding="utf-8-sig")
    fig,ax=plt.subplots(1,3,figsize=(14,4.8),layout="constrained")
    z=np.linspace(-18,cfg["max_depth_mm"],200)
    widths=[width(cfg,h) for h in z]
    ax[0].fill_betweenx(z,-np.array(widths),widths,color="#d3ede4",label="允许通道")
    for trial in loops:
        name="允许共享" if trial.auth.enabled else "仅主端"
        track=trial.rows
        t=[r["t_s"] for r in track]
        ax[0].plot([r["x_mm"] for r in track],[r["z_mm"] for r in track],lw=2,label=name)
        ax[1].plot(t,[r["force_n"] for r in track],lw=1.9,label=name)
    ax[0].set(xlabel="横向偏差 (mm)",ylabel="轴向压入量 (mm)")
    ax[1].set(xlabel="仿真时间 (s)",ylabel="接触力 (N)")
    ax[1].axhline(cfg["contact_n"],ls="--",color="#ac5826",label="允许旋拧的力阈值")
    modes=["halted","idle","manual","pending","shared"]
    ax[2].step(t,[modes.index(r["mode"]) for r in track],where="post",label="具备共享功能")
    ax[2].set(xlabel="仿真时间 (s)",yticks=range(len(modes)),
              yticklabels=["急停","待授权","手动","待确认","共享"],ylim=(-.3,4.3))
    for a in ax:
        a.grid(True)
        a.legend(loc="best",fontsize=9)
    fig.savefig(out/"fixture.png",dpi=150)
    plt.close(fig)
    r=summaries[-1]
    s="本次为键盘采集，可结合事件记录检查交接。" if args.manual else (
        f"相同主端输入下，通道外采样数由 {summaries[0]['outside_steps']} 变为 {r['outside_steps']}。")
    report(out,title="实验 16.2　共享自主与虚拟夹具",config=cfg,
           metrics={"夹具修正次数":r["corrections"],"最高接触力":f'{r["peak_n"]:.1f} N',
                    "急停锁存":f'{r["stopped_s"]:.2f} s',"拒绝事件":r["rejected"]},
           analysis=s+" 共享模式融合主端与对准参考，进入受限区域前约束横向偏差与轴向压入量。"
                    "目标信念仅由位置计算，不足以确认操作者意图。急停后必须解锁并重新接管，禁用期间的请求不会延后执行。",
           figures=[("fixture.png","位置通道、法向载荷与交接过程")],headless=args.headless,
           note=("键盘输入" if args.manual else "配对脚本输入")+"。ROS 2 控制 Isaac Sim 锚定机械臂。急停锁存关节保持指令，仍记录残余运动。"
                "夹具只约束共享参考。越界步数按全程实测位置统计，接触力为夹爪与灯泡的法向合力标量和。",
           headers=["策略","通道外采样","修正次数","最大力 (N)","最大有效旋角 (°)","末帧达标"],
           rows=[["允许共享" if row["assisted"] else "仅主端",row["outside_steps"],row["corrections"],
                  f'{row["peak_n"]:.1f}',f'{row["max_angle_deg"]:.1f}',"是" if row["success"] else "否"]
                 for row in summaries])


if __name__=="__main__":
    main()
