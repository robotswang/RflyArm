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
from common.teleop import Slave, manual_display, mapped, predict_step


class Loop:
    def __init__(self,sim,cfg,delay_ms,predict):
        self.cfg, self.predict = cfg,predict
        steps = delay_ms/(1000*cfg["dt_s"])
        if not (0<=steps<=cfg["duration_s"]/cfg["dt_s"]) or abs(steps-round(steps))>1e-8:
            raise ValueError("Each one-way delay must be an integer number of ticks within the run")
        self.lag, self.delay = round(steps),delay_ms
        self.slave = Slave(sim,cfg)
        self.history = [(self.slave.q,np.zeros(3))]
        self.commands, self.rows = [],[]
        self.mode = "manual"
        self.valid_from = 0

    def display(self,k):
        # The newest received state carries its source timestamp k - lag.
        stamp = max(0,k-self.lag)
        state = self.history[stamp]
        if self.predict:
            for i in range(stamp,k):
                source = i-self.lag
                cmd = self.commands[source] if source>=self.valid_from else np.zeros(3)
                state = predict_step(self.cfg,state,cmd)
        return state[0]

    def operator(self,display):
        x,z,angle = display
        target_z = 0.95 if abs(x)<3 else -3.
        gain = self.cfg["operator_gain_s"]
        twist = 48. if abs(x)<self.cfg["contact_band_mm"] and z>=self.cfg["min_press_mm"] and angle<35 else 0.
        return np.clip(np.array([-x*gain,(target_z-z)*gain,twist])/self.cfg["max_rate"],-1,1)

    def tick(self,k,master,event):
        cfg = self.cfg
        q,_ = self.history[-1]
        if event=="stop":
            self.mode="halted"
        elif event=="reset" and self.mode=="halted":
            self.mode="idle"
        elif event=="manual" and self.mode=="idle" and not np.any(master):
            self.mode="manual"
        shown = self.display(k)
        if master is None:
            master=self.operator(shown)
        cmd=mapped(cfg,master) if self.mode=="manual" else np.zeros(3)
        self.commands.append(cmd)
        if self.mode!="manual":
            self.valid_from=k+1
        issued = self.commands[k-self.lag] if k-self.lag>=self.valid_from else np.zeros(3)
        state,_,feedback = self.slave.tick(issued,self.mode=='manual')
        self.history.append(state)
        self.rows.append(dict(delay_ms=self.delay,predict=int(self.predict),t_s=(k+1)*cfg["dt_s"],
                              mode=self.mode,event=event, shown_x_mm=shown[0],shown_z_mm=shown[1],
                              shown_angle_deg=shown[2], display_error_mm=np.linalg.norm(shown[:2]-q[:2]),
                              master_x=master[0],master_z=master[1],master_twist=master[2],
                              issued_vx=issued[0],issued_vz=issued[1],issued_omega=issued[2],
                              executed_vx=state[1][0],executed_vz=state[1][1],executed_omega=state[1][2],
                              **feedback))
        return shown,self.mode

    def summary(self):
        xs = np.array([r["x_mm"] for r in self.rows])
        signs = np.sign(xs[abs(xs)>0.5])
        first = next((r["t_s"] for r in self.rows if r["success"]),None)
        return dict(delay_ms=self.delay,predict=int(self.predict),n=len(xs),
                    first_success_s=round(first,3) if first else "",final_success=self.rows[-1]["success"],
                    crossings=int(np.count_nonzero(np.diff(signs))),
                    tail_rms_mm=float(np.sqrt(np.mean(xs[len(xs)//2:]**2))),
                    display_rmse_mm=float(np.sqrt(np.mean([r["display_error_mm"]**2 for r in self.rows]))),
                    peak_n=max(r["force_n"] for r in self.rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_session_arguments(p)
    p.add_argument("--manual",action="store_true")
    p.add_argument("--delay-ms",type=int,default=100,help="one-way delay for manual mode")
    p.add_argument("--predict",action="store_true",help="predict the displayed state in manual mode")
    args=p.parse_args()
    if args.manual and args.headless:
        p.error("manual mode requires a desktop")
    cfg=load_config(HERE)
    if not cfg["delays_ms"] or max(cfg["delays_ms"])<=0 or min(cfg["operator_gain_s"],cfg["prediction_response_s"])<=0:
        p.error("Check delay list and model parameters")
    out=HERE/"outputs"
    with Session(attach=args.attach,headless=args.headless,arm_position=cfg["base_m"]) as sim:
        if args.manual:
            cfg.update(source="keyboard",manual_delay=args.delay_ms,manual_prediction=args.predict)
            test=Loop(sim,cfg,args.delay_ms,args.predict)
            manual_display(cfg,"16.1　"+("预测显示" if args.predict else "延迟显示")+f"　单向 {args.delay_ms} ms",test.tick)
            loops=[test]
            out=out/"manual"/f"{args.delay_ms}ms_{'prediction' if args.predict else 'delayed'}"
        else:
            cfg["source"]="feedback_script"
            loops=[]
            for delay in cfg["delays_ms"]:
                for predict in ((False,True) if delay else (False,)):
                    trial=Loop(sim,cfg,delay,predict)
                    for k in range(round(cfg["duration_s"]/cfg["dt_s"])):
                        trial.tick(k,None,"")
                    loops.append(trial)
    summary=[t.summary() for t in loops]
    save_csv(out/"trajectory.csv",[r for t in loops for r in t.rows])
    save_csv(out/"metrics.csv",summary)
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.5),layout="constrained")
    largest=max(t.delay for t in loops)
    for t in loops:
        if t.delay!=largest:
            continue
        for ax,field,label in zip(axes,["x_mm","twist_deg","display_error_mm"],
                                  ["横向偏差 (mm)","夹稳后旋拧进度 (°)","显示位置误差 (mm)"]):
            ax.plot([r["t_s"] for r in t.rows],[r[field] for r in t.rows],
                    label="预测" if t.predict else "延迟",lw=1.8)
            ax.set(xlabel="仿真时间 (s)",ylabel=label)
            ax.grid(True)
    axes[1].axhline(cfg["success_deg"],ls="--",color="#556b7d")
    axes[0].legend()
    fig.savefig(out/"delay.png",dpi=150)
    plt.close(fig)
    if args.manual:
        description="本次为一次键盘采集。需要配对比较时，应保持延迟和任务条件相同，交替测试两种显示模式。"
    else:
        a,b=[r for r in summary if r["delay_ms"]==largest][:2]
        description=(f"在单向 {largest} ms 下，预测前后显示位置均方根误差分别为 {a['display_rmse_mm']:.2f}、"
                     f"{b['display_rmse_mm']:.2f} mm，横向过零次数分别为 {a['crossings']}、{b['crossings']}。")
    report(out,title="实验 16.1　遥操作主从映射与通信滞后",config=cfg,
           metrics={"输入":"键盘" if args.manual else "反馈脚本","工况数":len(loops),
                    "末帧达标数":sum(r["final_success"] for r in summary),"最高单向延迟":f"{largest} ms"},
           analysis=description+" 预测显示把旧状态沿已发指令向前推算，可以减少依据过时画面反复修正的情况。"
                     "指令仍需传输，模型滞后和接触误差仍会影响操作。首次达标后也可能退出容差。",
           figures=[("delay.png",f"单向延迟 {largest} ms 下的运动与显示误差")],
           headless=args.headless,note="ROS 2 操作 Isaac Sim 锚定机械臂，测量末端位置、夹持力与灯泡松动角。仅做一次旋拧。"
                +("人工键盘输入，时间由仿真步长累计。" if args.manual else "统一反馈律代替操作者，不能据此推断真人表现。"),
           headers=["单向 (ms)","显示","首次达标 (s)","末帧达标","过零次数","后半程横向 RMS (mm)","显示 RMSE (mm)"],
           rows=[[r["delay_ms"],"预测" if r["predict"] else "延迟",r["first_success_s"] or "未达到",
                  "是" if r["final_success"] else "否",r["crossings"],f'{r["tail_rms_mm"]:.2f}',
                  f'{r["display_rmse_mm"]:.2f}'] for r in summary])


if __name__=="__main__":
    main()
