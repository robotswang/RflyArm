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
from live import evaluate
import numpy as np
from common.vehicle import ARM, mass_model
from simulation.robot.arm_kinematics import EndEffectorPose


def twist(cfg, tool, conditions):
    """Same normalized closure and wrist commands for both tool models."""
    delta, mu, resistance = conditions
    dt = cfg["dt_s"]
    close = cfg["close_s"]
    turn = cfg["twist_s"]
    stiffness = tool["stiffness_n_m"]
    theta = speed = peak = 0.
    lever = cfg["contact_radius_m"]
    stroke = cfg["stroke_m"]
    data = []
    steps = round((close + turn) / dt)
    for i in range(steps + 1):
        t = i * dt
        fraction = min(t / close, 1.)
        normalized = 1 - 2 * fraction
        compression = max(0., stroke * (1 - normalized) / 2 - cfg["gap_m"] + delta)
        rate = stroke / close if t < close and compression > 0 else 0.
        force = stiffness * compression + tool["damping_ns_m"] * rate
        peak = max(peak, force)
        # Regularized slip: the wrist cannot deliver more than mu * F * radius.
        cmd = cfg["turn_rad"] * max(0., min(1., (t - close) / turn))
        torque = min(mu * force * lever, cfg["torsion_nm_rad"] * max(0., cmd - theta))
        if i:
            alpha = (torque - resistance - cfg["drag_nms_rad"] * speed) / cfg["inertia_kg_m2"]
            speed = max(0., speed + dt * alpha)
            theta += speed * dt
        if i % 20 == 0 or i == steps:
            data.append(dict(time_s=t, gripper_cmd=normalized, wrist_rad=cmd, compression_m=compression,
                             contact_n=force, torque_nm=torque, angle_deg=np.degrees(theta)))
    return peak, float(np.degrees(theta)), data


def main():
    parser = argparse.ArgumentParser(description="统一动作下刚性夹爪与软体夹持器的配对比较")
    add_session_arguments(parser)
    parser.add_argument("--trials", type=int, help="成对扰动样本数")
    args = parser.parse_args()
    cfg = load_config(HERE)
    if args.trials is not None:
        cfg["trials"] = args.trials
    if cfg["trials"] < 1 or not 0 < cfg["dt_s"] <= .001:
        parser.error("试验对数至少为 1，时间步长须在 (0, 0.001] 秒内")
    if cfg["dt_s"] * cfg["drag_nms_rad"] >= cfg["inertia_kg_m2"]:
        parser.error("转动阻尼相对惯量过大，需减小时间步长")
    if not (0 < cfg["contact_n"] < cfg["force_limit_n"] and cfg["force_gain_per_n"] > 0
            and min(cfg["close_s"], cfg["twist_s"]) >= .1 and cfg["turn_rad"] > 0):
        parser.error("检查接触门限、反馈增益、夹持与旋拧时长及转角")
    q = ARM.solve(EndEffectorPose(*cfg["grasp_pose"]), np.zeros(5))
    reference = mass_model(q, grip=-1.)
    tools = [(name, cfg[name], label, color) for name, label, color in
             [("rigid","刚性夹爪","#086c80"), ("soft","软体夹持器","#ce5823")]]
    # Use one shared uncertainty realization per pair, independent of loop order.
    cases = []
    for seed in range(cfg["seed"], cfg["seed"] + cfg["trials"]):
        rng = np.random.default_rng(seed)
        cases.append((seed, (rng.uniform(-1, 1) * cfg["gap_error_m"],
                             rng.uniform(*cfg["friction"]), rng.uniform(*cfg["resistance_nm"]))))
    profiles = {}
    trials, traces, summary = [], [], []
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    for name, tool, label, color in tools:
        model = mass_model(q, soft_tool=tool if name == "soft" else None, grip=-1.)
        shift = 1000 * (model["com"] - reference["com"])
        peaks, successes = [], []
        for seed, c in cases:
            peak, degrees, history = twist(cfg, tool, c)
            ok = degrees > cfg["success_deg"] and peak <= cfg["force_limit_n"]
            peaks.append(peak)
            successes.append(int(ok))
            trials.append(dict(tool=name, seed=seed, gap_reduction_m=c[0], friction=c[1],
                               resistance_nm=c[2], peak_contact_n=peak, rotation_deg=degrees,
                               angle_ok=int(degrees > cfg["success_deg"]),
                               force_ok=int(peak <= cfg["force_limit_n"]), success=int(ok)))
            traces.extend(dict(tool=name, seed=seed, **item) for item in history)
            if seed == cfg["seed"]:
                profiles[name] = history
                times = [r["time_s"] for r in history]
                ax[0,0].plot(times, [r["contact_n"] for r in history], color=color, label=label)
                ax[0,1].plot(times, [r["angle_deg"] for r in history], color=color, label=label)
        wins = sum(successes)
        rate = wins / len(cases)
        summary.append(dict(tool=name, tool_mass_kg=model["modules"]["tool"], total_mass_kg=model["mass"],
                            com_x_m=model["com"][0], com_y_m=model["com"][1], com_z_m=model["com"][2],
                            shift_x_mm=shift[0], shift_y_mm=shift[1], shift_z_mm=shift[2],
                            shift_mm=np.linalg.norm(shift), mean_peak_n=np.mean(peaks),
                            max_peak_n=max(peaks), wins=wins, pairs=len(cases), success_rate=rate))
        ax[1,0].plot(range(1,len(cases)+1), peaks, color=color, marker="o", label=label)
        bars = ax[1,1].bar(label, 100*rate, color=color, width=.5)
        ax[1,1].bar_label(bars, [f"{wins}/{len(cases)}  ({rate:.1%})"], padding=3)
    out = HERE/"outputs"
    save_csv(out/"trials.csv", trials)
    save_csv(out/"contact.csv", traces)
    save_csv(out/"summary.csv", summary)
    for axis in [ax[0,0],ax[1,0]]:
        axis.axhline(cfg["force_limit_n"], color="#435870", ls="--", label="力上限")
        axis.set_ylabel("法向力 (N)")
        axis.legend(ncol=3, fontsize=9, loc="lower center", bbox_to_anchor=(.5,-.42))
    ax[0,0].set(title="首对试验 · 接触响应", xlabel="时间 (s)")
    ax[0,1].set(title="首对试验 · 灯泡松动角", xlabel="时间 (s)", ylabel="转角 (°)")
    ax[0,1].axhline(cfg["success_deg"], color="#435870", ls="--", label="角度门限")
    ax[0,1].legend()
    ax[1,0].set(title="各对试验的力峰值", xlabel="配对序号")
    ax[1,0].xaxis.get_major_locator().set_params(integer=True)
    ax[1,1].set(title="同时满足转角和力门限的比例", ylim=(0,115), ylabel="成功率 (%)")
    fig.savefig(out/"tools.png", dpi=150)
    plt.close(fig)

    with Session(attach=args.attach, headless=args.headless, arm_position=cfg["base_m"]) as sim:
        observed = evaluate(sim, cfg, tools, profiles, out)
    rigid, soft = summary
    analysis = (f'按 URDF 和工具质量估算，同一姿态更换工具后整机质心移动 {soft["shift_mm"]:.2f} mm，'
                f'局部模型平均峰值法向力变化 {soft["mean_peak_n"]-rigid["mean_peak_n"]:+.1f} N，'
                f'成功率变化 {(soft["success_rate"]-rigid["success_rate"])*100:+.1f} 个百分点。'
                '相同闭合指令产生的力取决于等效刚度，较小的法向力降低挤压风险，也可能使摩擦力矩不足。'
                '更换工具后需复核配平、闭合行程、力上限和防滑余量。')
    analysis += (f'首对目标力接入 Isaac Sim 后，原夹爪在刚性、柔顺两种控制下分别执行了'
                 f'{observed[0]["active_ticks"]}、{observed[1]["active_ticks"]} 个旋拧周期。'
                 '法向力未达门限时保持转角，超上限时释放。仿真中工具几何和材质不变，'
                 '实际法向力受指令限幅和机构响应影响，不能用局部模型的成功率代替闭环结果。')
    report(out, title="实验 2.2 更换末端执行器对整机动力学的影响", config=cfg,
           metrics={"局部模型配对数":len(cases),"质心偏移":f'{soft["shift_mm"]:.2f} mm',
                    "闭环峰值力":f'{observed[0]["peak_n"]:.1f} / {observed[1]["peak_n"]:.1f} N',
                    "闭环松动角":f'{observed[0]["turn_deg"]:.1f} / {observed[1]["turn_deg"]:.1f}°'},
           analysis=analysis,
           figures=[("live.png","Isaac Sim 与 ROS 2 · 原夹爪在两种力参考下各运行一次"),
                    ("tools.png","局部接触模型 · 统一闭合和旋拧指令下的配对结果")],
           headers=["力参考","工具质量 (g)","整机质量 (kg)","质心偏移 (mm)","模型成功率",
                    "闭环峰值 (N)","闭环松动 (°)","单次闭环"],
           rows=[[label, f'{r["tool_mass_kg"]*1000:.1f}', f'{r["total_mass_kg"]:.3f}',
                  f'{r["shift_mm"]:.2f}', f'{r["success_rate"]:.1%}', f'{obs["peak_n"]:.1f}',
                  f'{obs["turn_deg"]:.1f}', "超力释放" if obs["overload"] else
                  ("达标" if obs["success"] else "未达标")]
                 for r,(_,_,label,_),obs in zip(summary,tools,observed)],
           note=(f'未在 PhysX 中替换实体夹爪。软体工具用等效质量和力参考表示。'
                 f'松动角 > {cfg["success_deg"]:g}° 且峰值力 ≤ {cfg["force_limit_n"]:g} N 记为达标。'
                 '闭环峰值取控制窗口内收到的接触样本最大值，仅评价单次旋拧。'),
           headless=args.headless)


if __name__ == "__main__":
    main()
