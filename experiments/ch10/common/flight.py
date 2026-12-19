"""Short, paired Isaac Sim flight trials for the Chapter 10 frozen policies."""
from geometry_msgs.msg import PoseStamped, TwistStamped
import numpy as np

from experiments.ch07.common.ros_session import Session
from .lab import plt, save_csv
from .transfer import infer


def socket(sim):
    objs = sim.data["/ground_truth/objects"]["objects"]
    return np.asarray(next(obj["position_m"] for obj in objs if obj["id"] == "ceiling_socket"))


def sample(sim):
    p = sim.data["/drone/pose"].pose.position
    v = sim.data["/drone/velocity"].twist.linear
    task = sim.data["/task/states"]
    xyz = np.array([p.x, p.y, p.z])
    vel = np.array([v.x, v.y, v.z])
    if not np.isfinite([xyz, vel]).all() or not task["takeoff_enabled"] or task["platform_locked"]:
        raise RuntimeError("Expected valid live telemetry from the unlocked vehicle")
    return xyz, vel


def rollout(sim, cfg, scene, name, policy, origin):
    trial = cfg["flight"]
    scale = trial["m_per_mm"]
    shift = [float(scene[k] * scale) for k in ("x_mm", "y_mm")] + [0.]
    status = sim.reset(seed=scene["seed"], initial_pose=[*map(float, origin), 0., 0., 0., 1.],
                       target_offset_m=shift, mass_scale=scene["mass"],
                       friction_scale=scene["friction"], light_scale=scene["light"])
    sim.publish("/task/command", {"action": "takeoff"})
    sim.step(1)
    hold = PoseStamped()
    hold.header.stamp = sim.data["/drone/pose"].header.stamp
    hold.header.frame_id = "map"
    hold.pose.position.x, hold.pose.position.y, hold.pose.position.z = map(float, origin)
    hold.pose.orientation.w = 1.
    sim.publish("/drone/cmd_pose", hold)
    sim.step(trial["settle_steps"])
    # Project the current measured offset to the local model at a fixed scale.
    # The fitted regressors receive only synthetic image and probe features.
    steps = trial["steps"]
    dt = status["dt"] * steps
    history = []
    for cycle in range(trial["cycles"]):
        xyz, vel = sample(sim)
        goal = socket(sim)
        offset = (goal[:2] - xyz[:2]) / scale
        features = dict(scene, x_mm=offset[0], y_mm=offset[1], seed=scene["seed"] + cycle)
        detected, correction, _, mu = infer(cfg, policy, features)
        # Slow the approach for lower predicted traction.
        xy_speed = trial["gain"] * scale * correction * np.clip(mu, .4, 1.)
        xy_speed *= min(1., trial["max_mps"] / max(np.linalg.norm(xy_speed), 1e-8))
        z_speed = np.clip(2. * (origin[2] - xyz[2]), -.5, .5)
        cmd = TwistStamped()
        cmd.header.frame_id = "map"
        cmd.header.stamp = sim.data["/drone/pose"].header.stamp
        cmd.twist.linear.x, cmd.twist.linear.y = map(float, xy_speed)
        cmd.twist.linear.z = float(z_speed)
        sim.publish("/drone/cmd_vel", cmd)
        sim.step(steps)
        after, _ = sample(sim)
        distance = float(np.linalg.norm(socket(sim)[:2] - after[:2]))
        thrust = sim.data["/drone/rotor_states"]["thrust_n"]
        if len(thrust) != 6:
            raise RuntimeError("Expected six rotor measurements")
        history.append(dict(group=name, case=scene["case"], seed=scene["seed"], cycle=cycle,
                            episode=sim.status["episode_id"], step=sim.status["step"],
                            t_s=(cycle + 1) * dt, target_x_m=goal[0], target_y_m=goal[1],
                            x_m=xyz[0], y_m=xyz[1], z_m=xyz[2], vx_mps=vel[0], vy_mps=vel[1],
                            image_x_mm=detected[0], image_y_mm=detected[1],
                            localization_mm=np.linalg.norm(detected - offset), predicted_grip=mu,
                            cmd_vx=xy_speed[0], cmd_vy=xy_speed[1], cmd_vz=z_speed,
                            after_x_m=after[0], after_y_m=after[1], after_z_m=after[2],
                            before_m=np.linalg.norm(offset) * scale, after_m=distance,
                            altitude_error_m=abs(after[2] - origin[2]), thrust_n=sum(thrust)))
    return history


def flights(cfg, args, out, groups):
    trial = cfg["flight"]
    if not (0 < trial["steps"] <= 40 and 2 <= trial["cycles"] <= 100
            and 0 < trial["m_per_mm"] <= .05 and 0 < trial["gain"] <= 4
            and 0 < trial["max_mps"] <= .8 and 0 < trial["settle_steps"] <= 200
            and 1. <= trial["standoff_m"] <= 2.5 and 0 < trial["altitude_tol_m"] <= .5
            and 0 < trial["cases"] <= cfg["acceptance"]["cases"]):
        raise ValueError("Invalid flight scope or control settings")
    tolerance = cfg["alignment_mm"] * trial["m_per_mm"]
    rows, summaries = [], []
    with Session(attach=args.attach, headless=args.headless,
                 view=((1.6, -1.8, 7.35), (0., 0., 7.44))) as sim:
        sim.reset(seed=cfg["acceptance"]["seed"])
        origin = socket(sim)
        origin[2] -= trial["standoff_m"]
        for name, policy, cases in groups:
            for scene in cases[:trial["cases"]]:
                log = rollout(sim, cfg, scene, name, policy, origin)
                rows.extend(log)
                last = log[-1]
                ok = last["after_m"] <= tolerance and last["altitude_error_m"] <= trial["altitude_tol_m"]
                summaries.append(dict(group=name, case=scene["case"], episode=last["episode"],
                                      initial_m=log[0]["before_m"], end_m=last["after_m"],
                                      altitude_error_m=last["altitude_error_m"], aligned=int(ok),
                                      light=scene["light"], mass=scene["mass"], friction=scene["friction"],
                                      texture=scene["texture"], noise=scene["noise"],
                                      mean_thrust_n=np.mean([r["thrust_n"] for r in log])))
    if not any(np.hypot(r["cmd_vx"], r["cmd_vy"]) > .001 for r in rows):
        raise RuntimeError("No meaningful policy actions")
    if not any(abs(r["before_m"] - r["after_m"]) > 1e-5 for r in rows):
        raise RuntimeError("No measured response to policy commands")
    save_csv(out / "flight.csv", rows)
    save_csv(out / "flight_summary.csv", summaries)
    fig, (ax, dz) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    result = {}
    for name, _, _ in groups:
        records = [r for r in summaries if r["group"] == name]
        ok = sum(r["aligned"] for r in records)
        result[name] = [f"{ok}/{len(records)}", f'{1e3*np.mean([r["end_m"] for r in records]):.1f}']
        for axis, key in [(ax, "after_m"), (dz, "altitude_error_m")]:
            # Pair the same cases before averaging each sample time.
            data = [r for r in rows if r["group"] == name]
            values = np.array([r[key] for r in data]).reshape(len(records), trial["cycles"])
            axis.plot([r["t_s"] for r in data[:trial["cycles"]]], values.mean(0) * 1e3, label=name)
    for axis, threshold, title in [(ax, tolerance, "水平轴线偏差"), (dz, trial["altitude_tol_m"], "高度保持误差")]:
        axis.axhline(1e3*threshold, color="#5a6470", ls="--", label="门限")
        axis.set(xlabel="反馈控制时间 (s)", ylabel="距离 (mm)", title=title)
        axis.grid(True)
    ax.legend(fontsize=9, ncol=2)
    fig.savefig(out / "flight.png", dpi=145)
    plt.close(fig)
    return result
