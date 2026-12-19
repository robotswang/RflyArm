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
from servo import ambiguity, simulate
from common.flight import socket


def main():
    parser = argparse.ArgumentParser(description="Compare image and pose visual servoing")
    add_session_arguments(parser)
    args = parser.parse_args()
    cfg = load_config(HERE)
    bias = cfg["focal_bias_pct"]
    if not (0 < abs(bias) < 50 and 0 < cfg["dt_s"] < cfg["duration_s"] and cfg["gain"] > 0):
        parser.error("Check focal bias, dt, duration and gain")
    out = HERE / "outputs"
    traces, summary, table = [], [], []
    with Session(attach=args.attach, headless=args.headless, arm_position=[0.,0.,7.25]) as sim:
        sim.reset(seed=cfg["seed"])
        center, _ = socket(sim)
        for mode in ["IBVS", "PBVS"]:
            for offset in (0, bias):
                data = simulate(sim, center, cfg, mode, offset)
                traces.extend(data)
                r = data[-1]
                ok = r["position_mm"] <= cfg["max_error_mm"] and r["rotation_deg"] <= cfg["max_error_deg"]
                summary.append(dict(**r, aligned=int(ok)))
                table.append([mode, f"{offset:+g}%", f'{r["image_rmse_px"]:.3f}', f'{r["position_mm"]:.2f}',
                              f'{r["rotation_deg"]:.2f}', "达标" if ok else "未达标"])
    example = ambiguity(cfg)
    if example["center_shift_px"] > 1e-7 or not all(np.isfinite(r["image_rmse_px"]) for r in traces):
        raise RuntimeError("Invalid projection geometry")
    save_csv(out/"trajectory.csv", traces)
    save_csv(out/"comparison.csv", summary)
    save_csv(out/"center_case.csv", [example])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    for ax, (column, label) in zip(axes, [("image_rmse_px","特征均方根误差 (px)"),
                                          ("position_mm","位置误差 (mm)"), ("rotation_deg","姿态误差 (°)")]):
        for r in summary:
            samples = [p for p in traces if (p["control"], p["focal_bias_pct"]) == (r["control"], r["focal_bias_pct"])]
            color = "#076980" if r["control"] == "IBVS" else "#d25d21"
            ax.semilogy([p["t_s"] for p in samples], [max(p[column], 1e-6) for p in samples],
                        label=f'{r["control"]}  {r["focal_bias_pct"]:+g}%', color=color,
                        linestyle="--" if r["focal_bias_pct"] else "-")
        ax.set(xlabel="时间 (s)", ylabel=label)
        ax.grid(True)
    axes[0].legend()
    fig.savefig(out/"errors.png", dpi=155)
    plt.close(fig)
    a,b,c,d = (p["position_mm"] for p in summary)
    report(out, title="实验 5.1　两种视觉伺服的对准对比", config=cfg,
           metrics={"焦距偏差":f"{bias:+g}%", "IBVS 偏差组":f"{b:.2f} mm", "PBVS 偏差组":f"{d:.2f} mm",
                    "双项达标":f'{sum(p["aligned"] for p in summary)}/4'},
           analysis=f"相对准确标定，IBVS 与 PBVS 的末端位置误差分别变化 {b-a:+.2f}、{d-c:+.2f} mm。"
                    "本实验 IBVS 可直接使用示教图像及理想深度，PBVS 用有偏内参重建三维位姿，因而深度估计可产生偏差。"
                    f"将灯座沿光轴移远 100 mm 并绕光轴转动 20°，质心移动不足 0.001 px，"
                    f"但全部特征的均方根误差仍为 {example['feature_rmse_px']:.2f} px。只对准中心无法约束尺度和转角。",
           note="Isaac Sim 整机飞行，ROS 2 实测机体和灯座位姿生成稳像针孔投影。八个虚拟标志点采用手部相机标称内参，未使用渲染图像。控制量为三维速度和偏航角速度。",
           headers=["控制","焦距偏差","图像 (px)","位置 (mm)","姿态 (°)","双项判定"], rows=table,
           figures=[("errors.png","相同初始位姿和观测噪声 · 实线为准确标定，虚线为焦距有偏")], headless=args.headless)


if __name__ == "__main__":
    main()
