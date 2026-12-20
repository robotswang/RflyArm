"""Acquire real, contact-gated RflyArm demonstrations with sampled ROS 2 feedback."""
import numpy as np

FIELDS = ("t_s", "x_mm", "gap_mm", "angle_deg", "force_n", "vx_mm_s",
          "vz_mm_s", "omega_deg_s", "camera_s", "u_px", "v_px")
EVENTS = ("起点", "对准", "接触", "旋紧", "结束")


def project(c, x, gap):
    scale = c["focal_px"] / c["distance_mm"]
    return c["cx_px"] + scale*x, c["cy_px"] + scale*gap


def collect(sim, c, k, keyboard=None):
    """Both operators request the same primitives. Reject unsafe transitions."""
    from std_msgs.msg import Float64, Float64MultiArray

    manual = keyboard is not None
    label = ("H" if manual else "S") + f"{k+1:02d}"
    seed = c["seed"] + k
    rng = np.random.default_rng(seed)
    status = sim.reset(seed=seed, initial_pose=[*c["start_m"], 0., 0., 0., 1.])
    dt = status["dt"]
    rows = []
    pose = list(c["grasp"])
    pre = [*pose[:2], pose[2] - .013, *pose[3:]]
    wind = [*pose[:3], c["windup_rad"], pose[4]]
    low = float(sim.data["/task/states"]["progress_deg"])
    target = None
    grip = None

    def arm(goal):
        nonlocal target
        target = goal
        sim.publish("/arm/cmd_ee_pos", Float64MultiArray(data=goal))

    def gripper(value):
        nonlocal grip
        grip = value
        sim.publish("/gripper/cmd_position", Float64(data=value))

    def sample(stage):
        nonlocal low
        status = sim.step(c["sample_steps"])
        frame = sim.data["/contact/states"]
        if any(frame[key] != status[key] for key in ("episode_id", "step")):
            raise RuntimeError("接触样本与仿真步不同步")
        force = sum(hit["normal_force_n"] for hit in frame["contacts"]
                    if any("gripper" in p.lower() for p in hit["actors"])
                    and any(p.endswith("/target_bulb/Bulb") for p in hit["actors"]))
        task = sim.data["/task/states"]
        progress = float(task["progress_deg"])
        low = min(low, progress)
        tcp = sim.data["/arm/ee_pos"].data
        x, gap = 1000*(tcp[1]-pose[1]), 1000*(pose[2]-tcp[2])
        t = status["step"]*dt
        previous = rows[-1] if rows else None
        if previous:
            delta = t - previous["t_s"]
            vx = (x - previous["x_mm"])/delta
            vz = (previous["gap_mm"] - gap)/delta
            omega = (progress - previous["progress_deg"])/delta
        else:
            vx = vz = omega = 0.
        uv = project(c, x, gap) + rng.normal(0., c["pixel_sigma"], 2)
        rows.append(dict(source="isaac_keyboard" if manual else "isaac_script", demo=label,
                         t_s=t, x_mm=x, gap_mm=gap, angle_deg=progress-low, force_n=force,
                         vx_mm_s=vx, vz_mm_s=vz, omega_deg_s=omega,
                         camera_s=t+rng.normal(0., c["sync_sigma_ms"]*.001),
                         u_px=uv[0], v_px=uv[1], episode_id=status["episode_id"],
                         step=status["step"], primitive=stage, progress_deg=progress,
                         bulb_state=task["bulb_state"], tcp_x_m=tcp[0], tcp_y_m=tcp[1],
                         tcp_z_m=tcp[2], pitch_rad=tcp[3], goal_z_m=target[2] if target else None,
                         goal_pitch_rad=target[3] if target else None, gripper_cmd=grip,
                         next_action="hold"))
        if force > c["max_force_n"]:
            raise RuntimeError(f"{label} 接触力过大，终止示范")

    def hold(stage, seconds):
        for _ in range(round(seconds/(dt*c["sample_steps"]))):
            sample(stage)

    def confirm(action):
        if manual:
            keyboard(action, rows, lambda: hold("pause", .3))
        rows[-1]["next_action"] = action

    def check_contact():
        if any(r["force_n"] < c["contact_n"] for r in rows[-3:]):
            raise RuntimeError(f"{label} 未连续检测到夹持力，禁止旋拧")

    try:
        hold("settle", .5)
        confirm("align")
        arm(pre)
        hold("align", 5.2)
        if abs(rows[-1]["x_mm"]) > c["align_mm"]:
            raise RuntimeError(f"{label} 未对准，禁止靠近")
        confirm("approach")
        arm(pose)
        hold("approach", 1.1)
        gripper(1.)
        hold("open", .4)
        arm(wind)
        hold("windup", 2.4)
        if (abs(rows[-1]["gap_mm"]) > c["align_mm"] or
                abs(rows[-1]["x_mm"]) > c["align_mm"]):
            raise RuntimeError(f"{label} 未到夹持位，禁止闭合")
        if not manual and k % 2 == 0:
            hold("pause", .5)
        confirm("close")
        gripper(-1.)
        hold("close", 2.6)
        check_contact()
        confirm("loosen")
        check_contact()
        arm(pose)
        hold("loosen", 2.4)
        if not manual and k % 2:
            hold("pause", 1.1)
        if 180. - low < c["target_deg"]:
            raise RuntimeError(f"{label} 松动角不足，不能演示回拧")
        confirm("tighten")
        check_contact()
        arm(wind)
        hold("tighten", 2.4)
        hold("dwell", .3)
        landmarks(rows, c)
        return label, rows
    finally:
        # Open even if a safety gate rejects the requested motion.
        gripper(1.)
        sim.step(c["sample_steps"])


def replay(sim, c, keyboard=None):
    episodes = {}
    for k in range(c["demos"]):
        print(f"采集示范 {k+1}/{c['demos']}", flush=True)
        name, rows = collect(sim, c, k, keyboard)
        episodes[name] = rows
    return episodes


def landmarks(rows, c):
    """Use measured state only, never the script clock or an intended waypoint."""
    def contact(r):
        return (abs(r["x_mm"]) <= c["align_mm"] and
                c["contact_n"] <= r["force_n"] <= c["max_force_n"])

    def find(start, predicate):
        for i in range(start, len(rows)-1):
            if predicate(rows[i]):
                return i
        raise ValueError(f"{rows[0]['demo']} 缺少有序的对准、接触、旋紧事件")

    touch = find(1, contact)
    # The last continuous aligned approach leading into contact avoids early crossings.
    align = touch
    while align > 1 and abs(rows[align-1]["x_mm"]) <= c["align_mm"]:
        align -= 1
    if align >= touch:
        raise ValueError(f"{rows[0]['demo']} 接触前没有独立的对准帧")
    finish = find(touch+1, lambda r: contact(r) and r["angle_deg"] >= c["target_deg"]-1e-6)
    return [0, align, touch, finish, len(rows)-1]


def entities():
    return [
        dict(entity="socket", role="固定灯座", frame="map", data="ceiling_socket"),
        dict(entity="bulb", role="被旋拧灯泡", frame="socket", data="progress_deg, angle_deg, bulb_state"),
        dict(entity="gripper", role="夹爪 TCP", frame="flight_base", data="tcp_x_m, tcp_y_m, tcp_z_m, force_n"),
        dict(entity="camera", role="教学侧视投影", frame="image", data="camera_s, u_px, v_px"),
    ]
