from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import bootstrap
if __name__ == "__main__":
    bootstrap(__file__)
from common.lab import save_csv, report, plt, load_config

import argparse
import hashlib
import numpy as np
from fusion import SCENARIOS, trajectory, observations, estimate


def main():
    parser=argparse.ArgumentParser(description="Chapter 4.1 multi-sensor EKF")
    parser.add_argument("--trajectory",type=Path,help="Optional Chapter 7 exp01 telemetry.csv")
    parser.add_argument("--headless",action="store_true")
    args=parser.parse_args()
    cfg=load_config(HERE)
    low,high=cfg["fault_fraction"]
    if not (0<low<high<1 and 0<=cfg["dark_keep"]<=1 and cfg["dark_noise_ratio"]>=1):
        parser.error("Invalid failure window or lighting")
    latest=HERE.parents[1]/"ch07/exp01_control_variables/outputs/telemetry.csv"
    path=args.trajectory or (latest if latest.is_file() else HERE/"ch07_baseline.csv")
    t,p,source=trajectory(path,cfg)
    source=f"Isaac Sim / ROS 2 · {source} · {path.name} · {len(t)} 帧"
    cfg.update(source=source,interval_s=float(t[1]),
               source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    obs=observations(t,p,cfg)
    out=HERE/"outputs"
    metrics,trace,table=[],[],[]
    fig,axes=plt.subplots(3,1,figsize=(11,8),layout="constrained",sharex=True)
    for i,name in enumerate(SCENARIOS):
        rows=list(estimate(t,p,obs,cfg,i))
        trace.extend(rows)
        w=[r for r in rows if r["window"]]
        if not w:
            parser.error("No data in failure window")
        rmse=100*np.sqrt(np.mean([r["error_m"]**2 for r in w]))
        variance=1.e4*np.mean([r["trace_m2"] for r in w])
        speed=min(r["speed_limit_mps"] for r in w)
        gps=sum(r["gnss"] for r in w)
        pixels=sum(r["camera"] for r in w)
        metrics.append(dict(case=name,rmse_cm=rmse,trace_cm2=variance,min_speed_mps=speed,
                            gnss_count=gps,camera_count=pixels))
        table.append([name,gps,pixels,f"{rmse:.2f}",f"{variance:.2f}",f"{speed:.2f}"])
        for ax,(key,scale,label) in zip(axes,[("error_m",100,"位置误差 (cm)"),("trace_m2",1.e4,"位置协方差迹 (cm²)"),
                                              ("speed_limit_mps",1,"建议限速 (m/s)")]):
            ax.plot(t[1:],[scale*r[key] for r in rows],label=name,lw=1.6,
                    color=["#056a7e","#a84816","#6d48a2","#b57103"][i])
            ax.set_ylabel(label)
    save_csv(out/"posterior.csv",trace)
    save_csv(out/"window.csv",metrics)
    for ax in axes:
        ax.axvspan(low*t[-1],high*t[-1],color="#cbb99c",alpha=.18)
        ax.grid(True)
    axes[0].legend(loc="upper left",ncols=4)
    axes[-1].set_xlabel("时间 (s)")
    fig.savefig(out/"fusion.png",dpi=155)
    plt.close(fig)
    report(out,title="实验 4.1　多传感器融合定位与失效处理",config=cfg,
           metrics={r["case"]+" RMSE":f'{r["rmse_cm"]:.2f} cm' for r in metrics},
           analysis=f"共同观测窗口内，正常工况的位置协方差迹均值为 {table[0][4]} cm²，叠加失效时为 {table[3][4]} cm²。"
                    "侧墙和顶棚测距直接约束 Y、Z，X 更依赖卫星定位和图像重投影。误差是本次实现值，协方差是模型给出的不确定性。"
                    "水平最大主轴的三倍标准差越大，可用于制动的剩余距离越短，限速随之降低，余量耗尽时建议停止。",
           note=source+"。仿真位置作真值，惯性、像素、测距和 GNSS 观测按配置离线生成，假定姿态已知。限速是教学建议值，未驱动真实飞行器。",
           headers=["工况","定位帧","视觉帧","RMSE (cm)","协方差迹 (cm²)","最低限速 (m/s)"],rows=table,
           figures=[("fusion.png","阴影表示统计窗口。四种工况复用同一条轨迹和噪声序列。")],headless=args.headless)


if __name__=="__main__":
    main()
