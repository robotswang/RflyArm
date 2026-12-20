"""Deploy frozen alignment and twist policies on the anchored Isaac Sim arm."""
import numpy as np
from sensor_msgs.msg import JointState

from simulation.robot.arm_kinematics import EndEffectorPose, FlightArmKinematics
from simulation.robot.spec import ACTIVE_JOINT_NAMES
from experiments.ch07.common.ros_session import Session
from common.lab import plt, save_csv
from common.lamp import ACTIONS, LIMIT, STYLES


def load_n(frame):
    return sum(hit["normal_force_n"] for hit in frame["contacts"]
               if any("gripper" in a.lower() for a in hit["actors"])
               and any(a.endswith("/target_bulb/Bulb") for a in hit["actors"]))


def feedback(sim):
    task = sim.data["/task/states"]
    if not task["platform_locked"]:
        raise RuntimeError("Expected the anchored platform")
    x = 1000 * sim.data["/arm/ee_pos"].data[0]
    force = load_n(sim.data["/contact/states"])
    angle = 180.0 - float(task["progress_deg"])
    if not np.isfinite([x, force, angle]).all():
        raise RuntimeError("Non-finite arm telemetry")
    return x, force, angle


def rollout(sim, cfg, name, policy, project, motion):
    status = sim.reset(seed=cfg["seed"], initial_pose=[*cfg["base_m"], 0., 0., 0., 1.])
    period = round(cfg["step_s"] / status["dt"])
    if not 1 <= period <= 1000 or abs(period * status["dt"] - cfg["step_s"]) > 1e-8:
        raise ValueError("Choose a step_s that is a multiple of the physics step")
    joints = sim.data["/joint_states"]
    initial = [joints.position[joints.name.index(key)] for key in ACTIVE_JOINT_NAMES]
    ik = FlightArmKinematics(position_tolerance_m=1e-5, pitch_tolerance_rad=1e-4)
    ik.set_pitch_offset(sim.data["/arm/ee_pos"].data[3] - ik.forward_raw(initial).pitch)
    # IK branch at the lamp, followed by continuous local targets.
    seed = np.array([0., .5056, .3285, .8896, 1.57])

    def send(x_mm, pitch, grip, height=.563):
        nonlocal seed
        goal = EndEffectorPose(.001 * x_mm, .2, height, pitch, 1.57)
        seed = ik.solve_continuous(goal, seed)
        msg = JointState()
        msg.name = [*ACTIVE_JOINT_NAMES, "gripper"]
        msg.position = [*seed.tolist(), float(grip)]
        sim.publish("/joint_command", msg)

    pitch = .95
    # Approach from below with open fingers. Keep roll fixed throughout the stroke.
    send(cfg["initial_mm"], pitch, 1., height=.55)
    for _ in range(5):
        sim.step(round(.4 / status["dt"]))
    send(cfg["initial_mm"], pitch, 1.)
    sim.step(round(.5 / status["dt"]))
    x, force, angle = feedback(sim)
    initial_error = np.asarray(sim.data["/arm/ee_pos"].data[:3]) - [cfg["initial_mm"] / 1000, .2, .563]
    if np.linalg.norm(initial_error) > .005:
        raise RuntimeError(f"Failed to settle at the lamp: TCP error {initial_error} m")
    start = sim.status["step"]
    rows = []
    x_ref = cfg['initial_mm']
    for tick in range(1, cfg["ticks"] + 1):
        # Classify actual TCP error afresh; predicted states never drive this loop.
        cell = int(np.clip(np.rint(x), -LIMIT, LIMIT))
        proposal = int(policy[cell + LIMIT])
        applied = proposal if project is None else project[cell, proposal]
        shift, twist = ACTIONS[applied]
        pulse = cfg["pulse_mm"] if tick == cfg.get("pulse_step") else 0
        target = float(np.clip(x + shift + pulse, -LIMIT, LIMIT))
        # Common contact interlock. A twist request alone cannot advance the wrist.
        prev = pitch
        goal = prev
        if twist and cfg["contact_n"] <= force <= cfg["force_limit_n"]:
            goal = min(1.57, prev + np.deg2rad(cfg["nominal_twist_deg"]))
        # Interpolate the Cartesian stroke before IK. Stepping the joints to
        # their endpoints independently would displace the TCP under load.
        origin = x_ref
        elapsed, peak = 0, 0.
        while elapsed < period:
            count = min(period-elapsed, 5)
            elapsed += count
            phase = elapsed / period
            # Blend the lateral change over the first half, then let it settle.
            blend = min(2*phase, 1.)
            x_ref = origin + (target-origin)*blend**2*(3-2*blend)
            pitch = prev + (goal-prev)*phase
            send(x_ref, pitch, -1.)
            sim.step(count)
            nxt, load, turn = feedback(sim)
            peak = max(peak, max(map(load_n, sim.samples)))
            motion.append(dict(group=name, episode_id=status["episode_id"], tick=tick,
                               step=sim.status["step"], t_s=(sim.status["step"]-start)*status["dt"],
                               ref_mm=x_ref, actual_mm=nxt, pitch_command_rad=pitch,
                               pitch_actual_rad=sim.data["/arm/ee_pos"].data[3],
                               force_n=load, rotation_deg=turn))
            if peak > cfg["force_limit_n"]:
                break
        unsafe = peak > cfg["force_limit_n"]
        success = turn > cfg["success_deg"] and not unsafe
        rows.append(dict(group=name, train_seed=cfg["seed"], episode_id=status["episode_id"],
                         tick=tick, step=sim.status["step"], t_s=(sim.status["step"]-start)*status["dt"],
                         x_mm=x, cell_mm=cell, proposed=proposal, applied=applied,
                         changed=int(proposal != applied), shift_mm=shift, pulse_mm=pulse,
                         target_mm=target, next_mm=nxt, twist=twist, force_before_n=force,
                         wrist_command_rad=pitch, wrist_increment_deg=np.rad2deg(pitch-prev),
                         measured_pitch_rad=sim.data["/arm/ee_pos"].data[3],
                         measured_roll_rad=sim.data["/arm/ee_pos"].data[4],
                         force_n=load, peak_n=peak, rotation_deg=turn,
                         unsafe=int(unsafe), success=int(success)))
        x, force = nxt, load
        if unsafe or success:
            break
    send(x_ref, pitch, 1.)
    sim.step(25)
    return rows


def deploy(cfg, out, args, groups):
    if not (0 < cfg["contact_n"] < cfg["force_limit_n"] and abs(cfg["initial_mm"]) <= LIMIT):
        raise ValueError("Invalid contact threshold or initial offset")
    traces, motion = [], []
    with Session(attach=args.attach, headless=args.headless, arm_position=cfg["base_m"]) as sim:
        pub = sim.node.create_publisher(JointState, "/joint_command", 10)
        sim.pubs["/joint_command"] = pub
        sim._wait(lambda: pub.get_subscription_count() == 1, 8, "joint command bridge")
        for name, policy, project in groups:
            traces.append(rollout(sim, cfg, name, policy, project, motion))
    save_csv(out / "motion.csv", motion)
    save_csv(out / "live.csv", (r for group in traces for r in group))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    summary = []
    for trace, color in zip(traces, STYLES):
        last = trace[-1]
        series = [r for r in motion if r["group"] == last["group"]]
        for ax, key, label in zip(axes, ["next_mm", "peak_n", "rotation_deg"],
                                  ["横向误差 (mm)", "步内峰值力 (N)", "实测松动角 (°)"]):
            if key == "rotation_deg":
                ax.plot([r["t_s"] for r in series], [r[key] for r in series],
                        label=last["group"], color=color)
            else:
                ax.plot([r["t_s"] for r in trace], [r[key] for r in trace],
                        "o-", ms=4, label=last["group"], color=color)
            ax.set(xlabel="策略执行时间 (s)", ylabel=label)
            ax.grid(alpha=.25)
        result = "超力释放" if last["unsafe"] else "成功" if last["success"] else "到时未达标"
        summary.append(dict(group=last["group"], ticks=len(trace),
                            changes=sum(r["changed"] for r in trace),
                            peak_n=max(r["peak_n"] for r in trace),
                            rotation_deg=last["rotation_deg"], result=result))
    axes[1].axhline(cfg["force_limit_n"], color="#ac3030", ls="--")
    axes[2].axhline(cfg["success_deg"], color="#68727b", ls="--")
    if cfg.get("pulse_step"):
        axes[0].axvline(cfg["pulse_step"]*cfg["step_s"], ls=":", color="#68727b")
    axes[0].legend()
    fig.savefig(out / "deployment.png", dpi=155)
    plt.close(fig)
    save_csv(out / "deployment.csv", summary)
    return {r["group"] + " · 仿真": f"{r['rotation_deg']:.1f}° · {r['result']}" for r in summary}, (
        "Isaac Sim 各执行一次，使用首个训练种子的策略。每步先选动作，再以 5 个物理步为间隔插值下发。松动角取实测末值。" +
        "。".join(f"{r['group']}修正 {r['changes']} 次，接触峰值 {r['peak_n']:.1f} N"
                   for r in summary) + "。下表的批量统计来自离散模型。")
