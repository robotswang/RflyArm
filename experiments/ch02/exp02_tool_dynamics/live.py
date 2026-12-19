"""Use measured contact to regulate the standard gripper against two force profiles."""
import numpy as np
from sensor_msgs.msg import JointState

from common.lab import plt, save_csv
from simulation.robot.arm_kinematics import EndEffectorPose, FlightArmKinematics
from simulation.robot.spec import ACTIVE_JOINT_NAMES


def normal_force(sample):
    return sum(h["normal_force_n"] for h in sample["contacts"]
               if any("gripper" in actor.lower() for actor in h["actors"])
               and any(actor.endswith("/target_bulb/Bulb") for actor in h["actors"]))


def rollout(sim, cfg, tool, profile):
    """Replay the nominal closure through a force loop. A lost grasp stops pitch advance."""
    status = sim.reset(seed=cfg["seed"], initial_pose=[*cfg["base_m"], 0., 0., 0., 1.])
    ticks = round(.1 / status["dt"])
    period = ticks * status["dt"]
    nclose, nturn = [round(s / period) for s in (cfg["close_s"], cfg["twist_s"])]
    ik = FlightArmKinematics()
    js = sim.data["/joint_states"]
    q0 = [js.position[js.name.index(name)] for name in ACTIVE_JOINT_NAMES]
    ik.set_pitch_offset(sim.data["/arm/ee_pos"].data[3] - ik.forward_raw(q0).pitch)
    x, y, z, end_pitch, roll = cfg["grasp_pose"]
    start_pitch = end_pitch - cfg["turn_rad"]
    q = np.array([0., .5056, .3285, .8896, 1.57])

    def send(height, pitch, grip):
        nonlocal q
        q = ik.solve_continuous(EndEffectorPose(x, y, height, pitch, roll), q)
        msg = JointState()
        msg.name = [*ACTIVE_JOINT_NAMES, "gripper"]
        msg.position = [*q.tolist(), float(grip)]
        sim.publish("/joint_command", msg)

    for height, seconds in ((z-.013, 2.), (z, .5)):
        send(height, start_pitch, 1.)
        for _ in range(round(seconds / period)):
            sim.step(ticks)
    state = sim.data["/task/states"]
    tcp = sim.data["/arm/ee_pos"].data
    if not state["platform_locked"] or np.linalg.norm(np.asarray(tcp[:3])-[x, y, z]) > .006:
        raise RuntimeError(f"Check anchored initial TCP pose: {list(tcp)}")

    initial = float(state["progress_deg"])
    force = normal_force(sim.data["/contact/states"])
    t_ref = [r["time_s"] for r in profile]
    f_ref = [r["contact_n"] for r in profile]
    u_ref = [r["gripper_cmd"] for r in profile]
    rows = []
    relief = angle_cmd = 0.
    for k in range(1, nclose+nturn+5):
        t = k * period
        target_n = float(np.interp(t, t_ref, f_ref))
        command = float(np.interp(t, t_ref, u_ref))
        # Positive error opens the fingers. Never squeeze harder than nominal.
        correction = np.clip(cfg["force_gain_per_n"]*(force-target_n), -.04, .04)
        relief = float(np.clip(relief + correction, 0., .35))
        opening = min(1., command + relief)
        if k <= nclose:
            action = "close"
        elif k > nclose+nturn:
            action = "settle"
        elif force >= cfg["contact_n"]:
            action = "twist"
            angle_cmd = min(cfg["turn_rad"], angle_cmd + cfg["turn_rad"] / nturn)
        else:
            action = "hold"
        pitch = start_pitch + angle_cmd
        send(z, pitch, opening)
        status = sim.step(ticks)
        frame = sim.data["/contact/states"]
        if any(frame[key] != status[key] for key in ("episode_id", "step")):
            raise RuntimeError("Out-of-date contact sample")
        measured = normal_force(frame)
        peak = max(map(normal_force, sim.samples))
        turn = initial - float(sim.data["/task/states"]["progress_deg"])
        js = sim.data["/joint_states"]
        actual = js.position[js.name.index("gripper")]
        if not np.isfinite([turn, measured, peak, actual]).all():
            raise RuntimeError("Non-finite telemetry")
        stop = peak > cfg["force_limit_n"]
        rows.append(dict(tool=tool, episode_id=status["episode_id"], step=status["step"],
                         t_s=t, action=action, force_before_n=force, target_n=target_n,
                         nominal_cmd=command, relief=relief, grip_cmd=opening, grip=actual,
                         pitch_cmd_rad=pitch, pitch_rad=sim.data["/arm/ee_pos"].data[3],
                         force_n=measured, peak_n=peak, rotation_deg=turn, overload=int(stop)))
        force = measured
        if stop:
            break
    send(z, pitch, 1.)
    sim.step(ticks)
    return rows


def evaluate(sim, cfg, tools, profiles, out):
    pub = sim.node.create_publisher(JointState, "/joint_command", 10)
    sim.pubs["/joint_command"] = pub
    sim._wait(lambda: pub.get_subscription_count() == 1, 8, "joint command subscriber")
    history, results = [], []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for name, _, label, color in tools:
        rows = rollout(sim, cfg, name, profiles[name])
        history.extend(rows)
        peak = max(r["peak_n"] for r in rows)
        turn = rows[-1]["rotation_deg"]
        count = sum(r["action"] == "twist" for r in rows)
        ok = turn > cfg["success_deg"] and peak <= cfg["force_limit_n"]
        results.append(dict(tool=name, peak_n=peak, turn_deg=turn, active_ticks=count,
                            overload=rows[-1]["overload"], success=int(ok)))
        t = [r["t_s"] for r in rows]
        for ax, field in zip(axes, ("grip_cmd", "force_n", "rotation_deg")):
            ax.plot(t, [r[field] for r in rows], color=color, label=label)
        axes[1].plot(t, [r["target_n"] for r in rows], color=color, ls="--", lw=1)
    axes[0].legend()
    axes[1].axhline(cfg["force_limit_n"], color="#435870", ls=":")
    axes[2].axhline(cfg["success_deg"], color="#435870", ls=":")
    for ax, title in zip(axes, ("反馈调节后的夹爪指令", "目标力（虚线）与实测力 (N)", "灯泡实测松动角 (°)")):
        ax.set(title=title, xlabel="仿真时间 (s)")
        ax.grid(alpha=.2)
    fig.savefig(out/"live.png", dpi=150)
    plt.close(fig)
    save_csv(out/"live.csv", history)
    save_csv(out/"live_summary.csv", results)
    return results
