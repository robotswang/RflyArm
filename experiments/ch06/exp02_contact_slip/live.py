"""Single reduced-friction trial with a causal update of the active wrist target."""

import math
from statistics import median

from std_msgs.msg import Float64, Float64MultiArray
from contact import Detector


START = [0.06, -0.2, 7.751665]
GRASP = [0., .2, .563, 1.57, 1.57]
WINDUP = [0., .2, .563, .95, 1.57]
APPROACH = [0., .2, .55, 1.57, 1.57]


def capture(sim, status, stage, command):
    frame = sim.samples[-1]
    if any(frame[k] != status[k] for k in ("episode_id", "step")):
        raise RuntimeError("Stale contact data")
    hits = [p for p in frame["contacts"]
            if any("gripper" in a.lower() for a in p["actors"])
            and any(a.endswith("/target_bulb/Bulb") for a in p["actors"])]
    wrist = sim.data["/gripper/wrench"].wrench.torque
    return dict(episode_id=status["episode_id"], step=status["step"],
                t_s=status["step"]*status["dt"], stage=stage,
                friction_scale=status["config"]["friction_scale"],
                force_n=sum(p["normal_force_n"] for p in hits),
                torque_nm=math.hypot(wrist.x, wrist.y, wrist.z),
                slip_m_s=max((p["slip_m_s"] for p in hits if p["slip_m_s"] is not None),
                             default=None),
                progress_deg=float(sim.data["/task/states"]["progress_deg"]),
                pitch_rad=sim.data["/arm/ee_pos"].data[3],
                target_rad=command, detector="idle", residual_nm=None,
                next_action="keep", next_target_rad=None)


def live_trial(sim, cfg):
    status = sim.reset(seed=cfg["seed"], initial_pose=[*START, 0., 0., 0., 1.],
                       friction_scale=cfg["friction_scale"])
    dt = status["dt"]
    rows = []
    detector = Detector(cfg)
    correction = False
    command = None

    def arm(target):
        nonlocal command
        sim.publish("/arm/cmd_ee_pos", Float64MultiArray(data=target))
        command = target[3]

    def gripper(value):
        sim.publish("/gripper/cmd_position", Float64(data=value))

    def release(r, reason):
        r["next_action"] = reason
        gripper(1.)
        rows.append(capture(sim, sim.step(25), "release", command))

    for stage, duration in (("settle", .5), ("pregrasp", 5.2), ("grasp", 1.1),
                            ("open", .4), ("windup", 2.4), ("close", 2.6), ("twist", 2.4)):
        if stage in ("pregrasp", "grasp", "windup"):
            arm({"pregrasp": APPROACH, "grasp": GRASP, "windup": WINDUP}[stage])
        elif stage in ("open", "close"):
            gripper(1. if stage == "open" else -1.)
        elif stage == "twist":
            if any(r["force_n"] < cfg["contact_n"] for r in rows[-3:]):
                release(rows[-1], "release_no_contact")
                break
            rows[-1].update(next_action="start_twist", next_target_rad=GRASP[3])
            arm(GRASP)
            bias = median(r["torque_nm"] for r in rows if r["stage"] == "windup")
        remaining = round(duration/dt)
        while remaining > 0:
            steps = min(10 if stage == "twist" else 25, remaining)
            remaining -= steps
            r = capture(sim, sim.step(steps), stage, command)
            rows.append(r)
            if r["force_n"] > cfg["live_force_limit_n"]:
                release(r, "release_overload")
                return rows
            if stage != "twist":
                continue
            r["residual_nm"] = abs(r["torque_nm"] - bias)
            r["detector"] = detector.update(r["t_s"], r["force_n"], r["residual_nm"], r["slip_m_s"])
            if r["detector"] == "suspected_slip" and not correction and remaining:
                target = GRASP.copy()
                target[3] = WINDUP[3] + cfg["slow_ratio"]*(GRASP[3] - WINDUP[3])
                r.update(next_action="reduce_twist", next_target_rad=target[3])
                arm(target)
                correction = True
    return rows


def live_plot(plt, out, rows):
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), layout="constrained", sharex=True)
    times = [r["t_s"] for r in rows]
    events = [r for r in rows if r["next_action"] != "keep"]
    for ax, key, label in zip(axes, ["force_n", "torque_nm", "slip_m_s", "pitch_rad"],
                              ["夹持力 (N)", "腕力矩模长 (N·m)", "接触滑速 (m/s)", "腕角 (rad)"]):
        ax.plot(times, [r[key] for r in rows], lw=1.8, color="#087768", label="实测")
        for event in events:
            ax.axvline(event["t_s"], ls="--", color="#c2541e" if event["next_action"] == "reduce_twist" else "#426e96")
        ax.set_ylabel(label)
        ax.grid(True)
    axes[-1].step(times, [r["target_rad"] for r in rows], where="pre", lw=1.4, color="#9b4a22", label="指令")
    axes[-1].legend(loc="upper left", ncol=2)
    axes[-1].set_xlabel("仿真时间 (s)")
    fig.savefig(out / "live.png", dpi=150)
    plt.close(fig)
