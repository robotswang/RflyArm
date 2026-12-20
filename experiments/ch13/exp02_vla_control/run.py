from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import bootstrap
if __name__ == "__main__":
    bootstrap(__file__)

import argparse
from time import perf_counter
from experiments.ch07.common.ros_session import Session, add_session_arguments, bootstrap as load_ros

if __name__ == "__main__":
    load_ros(__file__)

from common.lab import save_csv, report, plt, load_config
import numpy as np
import torch
from common.vision import Encoder, fit, samples, view, LABELS, PROMPTS, MODEL, REVISION


def fit_velocity(encoder, adapter, images, labels, cfg):
    """Fit an instruction-conditioned target selection and a bounded velocity head."""
    probs = encoder.logits(encoder.encode(images), adapter).softmax(-1).cpu().numpy()
    rng = np.random.default_rng(cfg["seed"])
    classes = [np.flatnonzero(np.asarray(labels)==i) for i in range(3)]
    teacher, features = [], []
    for _ in range(300):
        ids = np.array([rng.choice(indices) for indices in classes])
        target = int(rng.integers(3))
        offsets = rng.uniform(-.25,.25,3)
        attention = probs[ids,target]
        features.append(np.average(offsets, weights=attention))
        teacher.append(np.clip(1.6*offsets[target], -cfg["max_mps"],cfg["max_mps"]))
    x = np.array(features)
    return float(x @ teacher / (x @ x + 1e-4))


def rollout(sim, encoder, adapter, gain, target, cfg, delay_ms):
    from geometry_msgs.msg import TwistStamped

    status = sim.reset(seed=cfg["seed"], initial_pose=[-.15, 0., 1.35, 0., 0., 0., 1.])
    sim.publish("/task/command", {"action":"takeoff"})
    sim.step(1)
    if not sim.data["/task/states"]["takeoff_enabled"]:
        raise RuntimeError("No takeoff acknowledgement")
    dt = status["dt"] * cfg["step_count"]
    positions = np.array([.18, 0., -.23])
    history = []
    for k in range(cfg["cycles"]):
        pose = sim.data["/drone/pose"]
        x = pose.pose.position.x
        rel = positions - x
        # Detector boxes are a controlled input, not a real camera measurement.
        ids = np.random.default_rng(cfg["seed"]+k).permutation(3)
        images = [view(int(j), 6 + k % 12) for j in ids]
        t0=perf_counter()
        raw = encoder.logits(encoder.encode(images),adapter).softmax(-1).cpu().numpy()
        attention = raw[:,target]
        confidence = float(attention.max())
        proposed = float(gain * np.average(rel[ids],weights=attention))
        elapsed = (perf_counter()-t0)*1000
        age = elapsed + delay_ms
        if not np.isfinite(proposed) or confidence < cfg["min_confidence"]:
            command, reason = 0., "uncertain"
        elif age > cfg["budget_ms"]:
            command, reason = 0., "stale"
        else:
            command = float(np.clip(proposed, -cfg["max_mps"], cfg["max_mps"]))
            reason = "limited" if command != proposed else "ok"
        msg = TwistStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = pose.header.stamp
        msg.twist.linear.x = command
        sim.publish("/drone/cmd_vel", msg)
        sim.step(cfg["step_count"])
        observed = sim.data["/drone/pose"].pose.position
        history.append(dict(extra_ms=delay_ms, t_s=(k+1)*dt, target=LABELS[target],
                            view_index=6 + k % 12, target_x_m=positions[target], x_m=observed.x, z_m=observed.z,
                            selected=LABELS[int(ids[attention.argmax()])], confidence=confidence,
                            inference_ms=elapsed, age_ms=age, raw_mps=proposed,
                            command_mps=command, error_m=abs(observed.x-positions[target]), reason=reason))
    return history


def main():
    parser=argparse.ArgumentParser(description="Language-guided lateral alignment with ROS 2")
    add_session_arguments(parser)
    parser.add_argument("--target",type=int,choices=range(3),default=1,help="0 bulb, 1 socket, 2 button")
    args=parser.parse_args()
    cfg=load_config(HERE)
    if not (0<cfg["max_mps"]<=0.5 and 0<cfg["step_count"]<=50 and 1<=cfg["cycles"]<=100
            and 0<=cfg["min_confidence"]<=1 and cfg["extra_ms"]>cfg["budget_ms"]>0):
        parser.error("invalid speed, timing or confidence limits")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    encoder=Encoder(cfg["device"])
    images,y=samples(cfg["train_per_class"],cfg["seed"])
    adapter,_=fit(encoder,images,y,cfg)
    gain=fit_velocity(encoder,adapter,images,y,cfg)
    cfg.update(instruction=PROMPTS[args.target],gain=gain,device=str(encoder.device),
               backbone=MODEL,revision=REVISION)
    with Session(attach=args.attach, headless=args.headless) as sim:
        groups=[rollout(sim,encoder,adapter,gain,args.target,cfg,ms) for ms in (0,cfg["extra_ms"])]
    out=HERE/"outputs"
    history=groups[0]+groups[1]
    assert all(abs(r["command_mps"])<=cfg["max_mps"] for r in history)
    assert all(r["reason"] in ("stale","uncertain") and r["command_mps"]==0 for r in groups[1])
    save_csv(out/"closed_loop.csv",history)
    fig, axes=plt.subplots(1,3,figsize=(13,4.4),layout="constrained")
    table=[]
    for name,group in zip(["实测时延","注入延迟"],groups):
        for ax,(key,label) in zip(axes,[("age_ms","决策耗时与注入延迟之和 (ms)"),("command_mps","速度指令 (m/s)"),
                                        ("error_m","水平误差 (m)")]):
            ax.plot([r["t_s"] for r in group],[r[key] for r in group],label=name,lw=2)
            ax.set(xlabel="仿真时间 (s)",ylabel=label)
            ax.grid(True)
        table.append([name, f'{np.median([r["age_ms"] for r in group]):.1f}',
                      sum(r["reason"]=="stale" for r in group),sum(r["reason"]=="uncertain" for r in group),
                      f'{group[-1]["error_m"]*100:.2f}'])
    axes[0].axhline(cfg["budget_ms"],ls="--",color="#a22",label="时限")
    axes[0].legend()
    fig.savefig(out/"latency.png",dpi=155)
    plt.close(fig)
    costs=[r["inference_ms"] for r in history]
    p95=np.percentile(costs,95)
    report(out,title="实验 13.2　VLA 的分层部署与实时性",config=cfg,
           metrics={"语言目标":LABELS[args.target],"推理中位数":f"{np.median(costs):.1f} ms",
                    "推理 P95":f"{p95:.1f} ms","高层时限":f'{cfg["budget_ms"]} ms'},
           note="使用 TinyCLIP、本地低秩适配和监督速度头构成小型视觉语言动作策略。图块来自预采集的 Isaac Sim RTX 测试视角，候选框偏移由仿真位姿计算，未接入在线检测器。飞行动力学和位姿来自 Isaac Sim。仅做横向对准。",
           analysis=f"实测组末端水平误差 {table[0][-1]} cm，注入延迟后为 {table[1][-1]} cm。"
                    "计时包括图像预处理、编码、与缓存的语言特征匹配及动作解码。注入延迟只参与时效判定。"
                    "策略输出映射到 map 系 X 向速度，超时或低置信度时发零速，由底层飞控制动。步进仿真不能证明实机实时性。",
           figures=[("latency.png","相同初态下的动作时效、速度与对准误差")],headless=args.headless,
           headers=["工况","决策年龄中位数 (ms)","超时次数","低置信次数","末端误差 (cm)"], rows=table)


if __name__ == "__main__":
    main()
