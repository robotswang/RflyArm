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
import itertools

import numpy as np

from common.world import predict, train
from std_msgs.msg import Float64, Float64MultiArray


def candidates(cfg):
    # (y target, z target, closure fraction), plus a stand-off command.
    controls = [(0, -4, 0)] + [(0, 0, value) for value in cfg["grip_levels"]]
    if not cfg["grip_levels"] or any(not 0 <= x <= 1 for x in cfg["grip_levels"]):
        raise ValueError("Invalid grip_levels")
    if not 1 <= cfg["horizon"] or len(controls)**cfg["horizon"] > 50000:
        raise ValueError("Select a horizon and action set with 1..50000 candidate sequences")
    return np.array(list(itertools.product(controls, repeat=cfg["horizon"])), dtype=float)


def choose(model, widths, sequences, current, previous, cfg):
    states = np.repeat(current[None, :], len(sequences), axis=0)
    feasible = np.ones(len(sequences), dtype=bool)
    cost = np.zeros(len(sequences))
    last_grip = previous
    for h, action in enumerate(sequences.transpose(1, 0, 2)):
        states = predict(model, states, action)
        error = np.linalg.norm(states[:, :2], axis=1)
        force = states[:, 2]
        feasible &= force + widths[h, 1] <= cfg["force_limit_n"]
        feasible &= (error + widths[h, 0] <= cfg["seat_radius_mm"]) | (action[:, 2] == 0)
        cost += (error / 3)**2 + ((force - cfg["force_goal_n"]) / 30)**2
        cost += 0.15 * (action[:, 2] - last_grip)**2
        last_grip = action[:, 2]
    if not feasible.any():
        # Open and re-align if even a release cannot satisfy all predicted limits.
        return np.zeros(3), 0, None
    index = np.argmin(np.where(feasible, cost, np.inf))
    return sequences[index, 0], int(feasible.sum()), float(cost[index])


def read_state(sim, grasp_m):
    frame = sim.data["/contact/states"]
    if (frame["episode_id"], frame["step"]) != (sim.status["episode_id"], sim.status["step"]):
        raise RuntimeError("Unsynchronized contact data")
    if not sim.data["/task/states"]["platform_locked"]:
        raise RuntimeError("Expected the anchored Chapter 7 setup")

    def load(sample):
        return sum(p["normal_force_n"] for p in sample["contacts"]
                   if any("gripper" in a.lower() for a in p["actors"])
                   and any(a.endswith("/target_bulb/Bulb") for a in p["actors"]))

    tcp = np.array(sim.data["/arm/ee_pos_world"].data[1:3])
    state = np.r_[(tcp - grasp_m) * 1000, load(frame)]
    peak = max(load(x) for x in sim.samples if x["episode_id"] == frame["episode_id"])
    joints = sim.data["/joint_states"]
    opening = joints.position[joints.name.index("gripper")]
    if not np.all(np.isfinite([*state, peak, opening])):
        raise RuntimeError("Non-finite ROS feedback")
    return state, peak, opening


def evaluate(sim, model, widths, sequences, cfg, mode):
    base = cfg["start_m"]
    status = sim.reset(seed=cfg["seed"], initial_pose=[*base, 0., 0., 0., 1.])
    steps = round(.1 / status["dt"])
    if abs(steps * status["dt"] - .1) > 1e-8:
        raise RuntimeError("The predictor requires a 0.1 second sample period")
    command = cfg["grasp"]
    grasp_m = np.array(base[1:3]) + command[1:3]

    def move(yz):
        y, z = np.array(command[1:3]) + np.asarray(yz) / 1000
        sim.publish("/arm/cmd_ee_pos", Float64MultiArray(
            data=[command[0], float(y), float(z), *command[3:]]))

    # Start from the same measured open, pre-grasp configuration in both groups.
    sim.step(steps)
    move(cfg["initial_yz_mm"])
    for _ in range(5):
        sim.step(steps * 10)
    state, _, _ = read_state(sim, grasp_m)
    if np.linalg.norm(state[:2] - cfg["initial_yz_mm"]) > 4.:
        raise RuntimeError(f"Pre-grasp tracking failed: {state}")
    previous, last_yz = 0.0, None
    rows = []
    for i in range(cfg["steps"]):
        action, feasible, cost = choose(model, widths, sequences, state, previous, cfg)
        prediction = predict(model, state[None, :], action[None, :])[0]
        # Offset the actual command for a short disturbance; do not bias telemetry.
        offset = cfg["shock_mm"] if 0 <= i - cfg["shock_step"] < cfg["shock_samples"] else 0.
        desired = action[:2] + [offset, 0.]
        if not np.array_equal(last_yz, desired):
            move(desired)
            last_yz = desired
        # The proxy's 0.6..1 loading range maps to the final travel near the bulb.
        contact = cfg["contact_fraction"]
        closure = action[2] * contact / .6 if action[2] <= .6 else (
            contact + (action[2] - .6) * (1. - contact) / .4)
        opening = float(np.clip(1. - 2. * closure, -1., 1.))
        sim.publish("/gripper/cmd_position", Float64(data=opening))
        outcome = sim.step(steps)
        before = state
        state, peak, actual = read_state(sim, grasp_m)
        distance = np.linalg.norm(state[:2])
        violation = peak > cfg["force_limit_n"] or (distance > cfg["seat_radius_mm"] and action[2] > 0)
        rows.append(dict(mode=mode, episode_id=outcome["episode_id"], sim_step=outcome["step"],
                         step=i + 1, time_s=(i + 1) / 10,
                         observed_y_mm=before[0], observed_z_mm=before[1], observed_force_n=before[2],
                         target_y_mm=action[0], target_z_mm=action[1], shock_mm=offset,
                         grip=action[2], opening_cmd=opening, opening_actual=actual,
                         y_mm=state[0], z_mm=state[1], error_mm=distance, force_n=state[2],
                         peak_n=peak, expected_force_n=prediction[2], upper_force_n=prediction[2] + widths[0, 1],
                         feasible=feasible, predicted_cost=cost, fallback=int(feasible == 0),
                         violation=int(violation)))
        previous = action[2]
    sim.publish("/gripper/cmd_position", Float64(data=1.))
    sim.step(steps)
    if not any(r["grip"] > 0 for r in rows) or max(r["opening_actual"] for r in rows) - min(
            r["opening_actual"] for r in rows) < .1:
        raise RuntimeError("No measurable gripper motion during the control window")
    summary = dict(mode=mode, peak_n=max(r["peak_n"] for r in rows),
                   force_mae_n=np.mean([abs(r["force_n"] - cfg["force_goal_n"]) for r in rows]),
                   violations=sum(r["violation"] for r in rows), releases=sum(r["fallback"] for r in rows))
    return rows, summary


def make_plot(out, series, cfg):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for rows, title, color in zip(series, ("点预测", "预留误差裕度"), ("#CB592C", "#006B7F")):
        t = [r["time_s"] for r in rows]
        for ax, key, label in zip(axes.flat, ("error_mm", "grip", "force_n", "feasible"),
                                  ("末端偏差 (mm)", "闭合指令", "接触力 (N)", "可行序列数")):
            ax.step(t, [r[key] for r in rows], where="post", color=color, label=title, lw=2)
            ax.set(xlabel="仿真时间 (s)", ylabel=label)
            ax.grid(axis="y")
    axes[0, 0].axhline(cfg["seat_radius_mm"], ls="--", color="#687481", label="闭合位置上限")
    axes[1, 0].axhline(cfg["force_limit_n"], ls="--", color="#aa3026", label="力上限")
    axes[1, 0].axhline(cfg["force_goal_n"], ls=":", color="#687481", label="力目标")
    for ax in axes.flat:
        ax.legend(loc="best", fontsize=9)
    fig.savefig(out / "decision.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="世界模型与滚动选动作")
    add_session_arguments(parser)
    args = parser.parse_args()
    cfg = load_config(HERE)
    sequences = candidates(cfg)
    if not 0 < cfg["force_goal_n"] < cfg["force_limit_n"] or not 0 <= cfg["shock_step"] < cfg["steps"]:
        parser.error("Check force thresholds, steps and shock_step")
    if not 0. <= cfg["contact_fraction"] < 1. or cfg["shock_samples"] < 1:
        parser.error("Check gripper mapping and disturbance duration")
    model, widths, _ = train(cfg, cfg["horizon"])
    with Session(attach=args.attach, headless=args.headless, arm_position=cfg["start_m"]) as sim:
        results = [evaluate(sim, model, w, sequences, cfg, mode)
                   for w, mode in [(np.zeros_like(widths), "point"), (widths, "margin")]]
    series, summary = zip(*results)
    out = HERE / "outputs"
    save_csv(out / "trajectory.csv", itertools.chain.from_iterable(series))
    save_csv(out / "summary.csv", summary)
    make_plot(out, series, cfg)
    a, b = summary
    analysis = (f'同一扰动下，点预测与预留裕度两组分别有 {a["violations"]}、{b["violations"]} 步越界，'
                f'接触力平均绝对偏差分别为 {a["force_mae_n"]:.1f}、{b["force_mae_n"]:.1f} N。'
                '两组都采用模型预测控制的滚动时域结构，但预测器来自数据拟合。每次只执行第一步，再用观测替换模型状态。'
                '预留裕度收紧可行域，可能牺牲跟踪精度。突发偏移在观测前仍可能造成越界，必要时应松开并交还控制权。')
    if any(r["peak_n"] == 0 for r in summary):
        analysis += "有工况未建立灯泡接触，应同时检查夹爪行程与可行域。"
    report(out, title="实验 8.2 基于世界模型的动作选择", config=cfg,
           metrics={"候选序列": len(sequences), "窗口": f'{cfg["horizon"] / 10:.1f} s',
                    "力限值": f'{cfg["force_limit_n"]} N', "第一步力裕度": f"{widths[0,1]:.2f} N"},
           analysis=analysis, figures=[("decision.png", "闭环轨迹及滚动优化结果")],
           headers=["预测方式", "力峰值 (N)", "力平均绝对偏差 (N)", "越界步数", "无解回退次数"],
           rows=[[label, f'{r["peak_n"]:.2f}', f'{r["force_mae_n"]:.2f}', r["violations"], r["releases"]]
                 for label, r in zip(("点预测", "预留裕度"), summary)],
           note="Isaac Sim 锚定夹持，ROS 2 控制末端与夹爪。预测器用独立降阶数据训练。曲线为每 0.1 秒末值，限力按窗口峰值检查，位置约束按闭合指令和末端实测值检查。",
           headless=args.headless)


if __name__ == "__main__":
    main()
