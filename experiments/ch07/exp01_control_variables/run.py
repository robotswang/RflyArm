"""Chapter 7.1: paired controller and single-factor comparisons on RflyArm."""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.report import control_report
from common.ros_session import Session, add_session_arguments, bootstrap

if __name__ == "__main__":
    bootstrap(__file__)

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from controllers import Controller


def xyz(v):
    return [v.x, v.y, v.z]


def state(sim):
    pose = sim.data["/drone/pose"].pose
    return (xyz(pose.position), [*xyz(pose.orientation), pose.orientation.w],
            xyz(sim.data["/drone/velocity"].twist.linear), xyz(sim.data["/imu/data"].angular_velocity))


def control_step(sim, control, measured, target, mode, steps):
    from geometry_msgs.msg import TwistStamped, WrenchStamped

    values = control.update(*measured, target)
    rot = Rotation.from_quat(measured[1])
    ref = rot * Rotation.from_rotvec(control.attitude_error_rad)
    if mode == "wrench":
        msg = WrenchStamped()
        msg.header.frame_id = "flight_base"
        msg.wrench.force.z, msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z = values
        topic = "/drone/cmd_wrench"
    else:
        msg = TwistStamped()
        msg.header.frame_id = "map"
        rate = rot.apply(values[1:])
        msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z = rate.tolist()
        msg.twist.linear.z = float(np.clip(1.3 * (target[2] - measured[0][2]), -0.6, 0.6))
        topic = "/drone/cmd_vel"
    msg.header.stamp = sim.data["/drone/pose"].header.stamp
    sim.publish(topic, msg)
    if mode == "rate":
        # The velocity watchdog measures wall time. Hold this one observation's
        # command during slow Kit frames, without advancing the controller again.
        episode = sim.status["episode_id"]
        end_step = sim.status["step"] + steps

        def refresh_rate():
            task = sim.data.get("/task/states", {})
            if (sim.status["episode_id"] == episode and sim.status["step"] < end_step
                    and not task.get("angular_limit_latched") and task.get("flight_control_mode") != "braking"):
                sim.pubs[topic].publish(msg)

        # Leave room for protection feedback before refreshing within the 0.5 s limit.
        timer = sim.node.create_timer(0.2, refresh_rate)
        try:
            sim.step(steps)
        finally:
            sim.node.destroy_timer(timer)
    else:
        sim.step(steps)
    return ref.as_euler("xyz", degrees=True)


def trial(sim, cfg, condition, name, seed):
    mode = cfg["actuation"]
    rng = random.Random(seed)
    start = list(cfg["initial_xyz"])
    radius = cfg["initial_xy_jitter_m"]
    start[:2] = [x + rng.uniform(-radius, radius) for x in start[:2]]
    change = cfg["conditions"][condition]
    status = sim.reset(seed=seed, initial_pose=start + [0, 0, 0, 1],
                       control_mode="wrench" if mode == "wrench" else "internal", **change)
    # Use the physical socket's projection, including its configured offset.
    socket = next(x for x in sim.data["/ground_truth/objects"]["objects"] if x["id"] == "ceiling_socket")
    target = [*socket["position_m"][:2], cfg["alignment_height_m"]]
    steps = 1 if mode == "wrench" else cfg["rate_steps"]
    dt = status["dt"] * steps
    ctrl = Controller(name, {**cfg["gains"], **cfg[mode]}, dt)
    key = dict(experiment="exp01", group=f"{condition}_{name}", seed=seed,
               condition=condition, controller=name, actuation=mode, episode_id=status["episode_id"])
    sim.publish("/task/command", {"action": "takeoff"})
    sim.step(1)
    if not sim.data["/task/states"]["takeoff_enabled"]:
        raise RuntimeError("Takeoff not acknowledged")
    history = []
    peak, held, unsafe = 0.0, 0, False
    measured = state(sim)
    for tick in range(1, round(cfg["duration_s"] / dt) + 1):
        ref = control_step(sim, ctrl, measured, target, mode, steps)
        rotors = sim.data["/drone/rotor_states"]
        task = sim.data["/task/states"]
        if mode == "wrench" and rotors["control_mode"] != "wrench":
            raise RuntimeError("External command expired or was rejected")
        if mode == "rate" and not task["angular_limit_latched"] and task["velocity_control_mode"] != "angular":
            flight = task.get("flight_control_mode")
            raise RuntimeError(
                f"Angular rate control lost at {condition}/{name}, seed {seed}, "
                f"step {sim.status['step']}: flight={flight}, velocity={task['velocity_control_mode']}"
            )
        measured = state(sim)
        pos, quat, vel, _ = measured
        attitude = Rotation.from_quat(quat)
        roll, pitch, yaw = attitude.as_euler("xyz", degrees=True)
        tilt = math.degrees(math.acos(np.clip(attitude.as_matrix()[2, 2], -1, 1)))
        err, speed = math.dist(pos, target), math.hypot(*vel)
        force = max((sum(p["normal_force_n"] for p in frame["contacts"]
                         if any("/rflyarm/" in path for path in p["actors"]))
                     for frame in sim.samples), default=0)
        peak = max(peak, force)
        tracking = (err <= cfg["position_tolerance_m"] and tilt <= cfg["tilt_tolerance_deg"]
                    and speed <= cfg["speed_tolerance_mps"])
        held = held + 1 if tracking else 0
        history.append(dict(**key, t_s=round(tick * dt, 7), roll_deg=roll, pitch_deg=pitch,
                            yaw_deg=yaw, roll_ref_deg=ref[0], pitch_ref_deg=ref[1],
                            x_m=pos[0], y_m=pos[1], z_m=pos[2], speed_mps=speed,
                            position_error_m=err, tilt_deg=tilt, contact_n=force,
                            saturated=int(any(rotors["saturated"]))))
        unsafe = bool(tilt > cfg["unsafe_tilt_deg"] or peak > cfg["contact_limit_n"]
                      or pos[2] < 0.45 or task["angular_limit_latched"])
        if unsafe:
            break

    success = held * dt + 1e-9 >= cfg["hold_s"]
    result = dict(**key, success=int(success), unsafe=int(unsafe), peak_contact_n=peak,
                  deadline_missed=int(not success and not unsafe), duration_s=history[-1]["t_s"],
                  initial_x_m=start[0], initial_y_m=start[1], target_x_m=target[0], target_y_m=target[1],
                  final_error_m=err, max_tilt_deg=max(r["tilt_deg"] for r in history),
                  rmse_m=math.sqrt(np.mean([r["position_error_m"]**2 for r in history])),
                  saturation_fraction=np.mean([r["saturated"] for r in history]))
    return result, history


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def comparisons(rows):
    """Compute paired differences on the same seeds, in percentage points."""
    groups = {}
    for row in rows:
        group = row["group"]
        group_rows = groups.setdefault(group, {})
        seed = int(row["seed"])
        if seed in group_rows:
            raise ValueError(f"Duplicate seed {seed} in {group}")
        group_rows[seed] = row
    pairs = []
    for group in groups:
        condition, ctrl = group.rsplit("_", 1)
        if ctrl == "PID":
            pairs.append((f"{condition}_PD", group, "controller"))
        if condition != "baseline":
            pairs.append((f"baseline_{ctrl}", group, condition))
    for a, b, factor in pairs:
        if not groups[a].keys() == groups[b].keys():
            raise ValueError(f"Different seed sets in {a} and {b}")
        seeds = sorted(groups[a])
        def average(label, field):
            return sum(float(groups[label][s][field]) for s in seeds) / len(seeds)

        rate_a, rate_b = average(a, "success"), average(b, "success")
        yield dict(factor=factor, reference=a, variant=b, pairs=len(seeds),
                   rate_reference=rate_a, rate_variant=rate_b,
                   delta_pp=100 * (rate_b - rate_a),
                   delta_rmse_m=average(b, "rmse_m") - average(a, "rmse_m"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_session_arguments(parser)
    parser.add_argument("--trials", type=int, help="Number of paired seeds per condition")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--actuation", choices=["rate", "wrench"], help="Command angular rates or direct torque")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf8"))
    for name in ("seed", "trials", "actuation"):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    n = cfg["trials"]
    if not 1 <= cfg["rate_steps"] <= 25 or not 0 < cfg["hold_s"] <= cfg["duration_s"]:
        parser.error("Invalid sample period or hold duration")
    if n < 1 or cfg["seed"] < 0 or cfg["seed"] + n > 2**32:
        parser.error("Provide at least one valid paired uint32 seed")
    if cfg["actuation"] not in ("wrench", "rate"):
        parser.error("Invalid control interface")
    if cfg["conditions"].get("baseline") != {} or any(
        len(fields) != 1 for key, fields in cfg["conditions"].items() if key != "baseline"
    ):
        parser.error("Require an unchanged baseline and one change per condition")
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    trials, telemetry = [], []
    with Session(attach=args.attach, headless=args.headless) as sim:
        for i in range(n):
            for condition in cfg["conditions"]:
                for name in (("PD", "PID") if i % 2 == 0 else ("PID", "PD")):
                    row, path = trial(sim, cfg, condition, name, cfg["seed"] + i)
                    print(f"[7.1] {i+1}/{n} {row['group']} success={row['success']} "
                          f"error={row['final_error_m']:.4f} m tilt={row['max_tilt_deg']:.2f} deg",
                          flush=True)
                    trials.append(row)
                    telemetry.extend(path)
    save(out / "telemetry.csv", telemetry)
    save(out / "trials.csv", trials)
    save(out / "comparison.csv", list(comparisons(trials)))
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf8")
    from plot import render
    render(out)
    control_report(out, cfg, trials)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
