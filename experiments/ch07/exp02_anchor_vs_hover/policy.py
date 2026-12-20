"""A single timed, base-relative grasp and twist for both platform conditions."""

import math
import random


def paired_offset(config, seed):
    radius = config["offset_xy_m"]
    rng = random.Random(seed)
    return [rng.uniform(-radius, radius), rng.uniform(-radius, radius), 0.0]


def grip_force(contacts):
    """Sum finger-to-bulb normal loads at one instant, not the net force vector."""
    return sum(
        float(point["normal_force_n"]) for point in contacts
        if any("gripper" in path.lower() for path in point["actors"])
        and any(path.endswith("/target_bulb/Bulb") for path in point["actors"])
    )


def record(sim, state, key, stage, start, trajectory, forces):
    episode, step, dt = state["episode_id"], state["step"], state["dt"]
    for sample in sim.samples:
        if sample["episode_id"] != episode:
            raise RuntimeError("Contact sample belongs to a different episode")
        forces.append(dict(
            **key, stage=stage, step=sample["step"], t_s=sample["step"] * dt,
            contact_n=grip_force(sample["contacts"]),
        ))
    if not sim.samples or sim.samples[-1]["step"] != step:
        raise RuntimeError("No contact feedback for the last physics step")

    task = sim.data["/task/states"]
    if task["platform_locked"] != (key["group"] == "anchor"):
        raise RuntimeError(f"Unexpected platform mode at step {step}")
    pose = sim.data["/drone/pose"].pose
    p, q = pose.position, pose.orientation
    tcp = sim.data["/arm/ee_pos_world"].data
    tilt_cos = 1.0 - 2.0 * (q.x**2 + q.y**2)
    trajectory.append(dict(
        **key, stage=stage, step=step, t_s=step * dt,
        base_x_m=p.x, base_y_m=p.y, base_z_m=p.z,
        base_drift_mm=1000 * math.dist(start, (p.x, p.y, p.z)),
        tilt_deg=math.degrees(math.acos(max(-1.0, min(1.0, tilt_cos)))),
        tcp_x_m=tcp[0], tcp_y_m=tcp[1], tcp_z_m=tcp[2],
        progress_deg=float(task["progress_deg"]), contact_n=forces[-1]["contact_n"],
    ))


def trial(sim, cfg, group, seed, offset):
    """Run one paired treatment. Protocol errors propagate instead of scoring as failures."""
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Float64, Float64MultiArray

    start = cfg["initial_position_m"]
    wind = cfg.get("wind_y_mps", 0.0)
    status = sim.reset(
        initial_pose=[*start, 0.0, 0.0, 0.0, 1.0], seed=seed, target_offset_m=offset,
        control_mode="internal", wind_mps=[0.0, wind, 0.0], external_force_n=[0.0] * 3,
        battery_scale=1.0, mass_scale=1.0, inertia_scale=1.0, friction_scale=1.0,
        bulb_mass_kg=0.1, light_scale=1.0, sensor_delay_ms=0,
    )
    if status["scenario"] != "standard":
        raise RuntimeError("Experiment 7.2 requires the standard simulation")
    dt = status["dt"]
    experiment = f"exp02_wind_{wind:g}" if wind else "exp02"
    key = dict(experiment=experiment, group=group, seed=seed, episode_id=status["episode_id"])
    trajectory, forces = [], []

    # Both groups advance one tick. Only the hover group releases the startup lock.
    if group == "hover":
        sim.publish("/task/command", {"action": "takeoff"})
    state = sim.step(1)
    record(sim, state, key, "settle", start, trajectory, forces)
    if group == "hover":
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = start
        goal.pose.orientation.w = 1.0
        sim.publish("/drone/cmd_pose", goal)

    # The sequence is identical to one turn of the original removal demo.
    # Advance by simulation time so host CPU/GPU load cannot stretch a phase.
    boundary = {}
    for stage in ("settle", "pregrasp", "grasp", "open", "windup", "close", "twist"):
        if stage in ("open", "close"):
            cmd = Float64(data=1.0 if stage == "open" else -1.0)
            sim.publish("/gripper/cmd_position", cmd)
        elif stage != "settle":
            pose = cfg["grasp" if stage == "twist" else stage]
            sim.publish("/arm/cmd_ee_pos", Float64MultiArray(data=pose))
        remaining = round(cfg["duration_s"][stage] / dt) - int(stage == "settle")
        while remaining > 0:
            count = min(cfg["sample_steps"], remaining)
            state = sim.step(count)
            record(sim, state, key, stage, start, trajectory, forces)
            remaining -= count
        boundary[stage] = trajectory[-1]["progress_deg"]

    # The task publishes remaining angle. Closing can itself rotate the lamp.
    rotation = boundary["close"] - boundary["twist"]
    peak = max(row["contact_n"] for row in forces)
    duration = trajectory[-1]["t_s"]
    result = dict(
        **key, success=int(rotation > cfg["success_deg"]),
        unsafe=int(peak > cfg["force_limit_n"]), peak_contact_n=peak,
        deadline_missed=int(duration > cfg["deadline_s"]), duration_s=duration,
        offset_x_m=offset[0], offset_y_m=offset[1],
        close_deg=boundary["windup"] - boundary["close"], rotation_deg=rotation,
        peak_drift_mm=max(row["base_drift_mm"] for row in trajectory),
        peak_tilt_deg=max(row["tilt_deg"] for row in trajectory),
    )
    return result, trajectory, forces
