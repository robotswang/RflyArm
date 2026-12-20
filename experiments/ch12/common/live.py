"""Execute a generated trajectory in the standard anchored lamp scene via ROS 2."""

import numpy as np
from sensor_msgs.msg import JointState

from simulation.robot.arm_kinematics import EndEffectorPose, FlightArmKinematics
from simulation.robot.spec import ACTIVE_JOINT_NAMES
from experiments.ch07.common.ros_session import Session

BASE = [0.06, -0.2, 7.751665]


def load(frame):
    return sum(p["normal_force_n"] for p in frame["contacts"]
               if any("gripper" in a.lower() for a in p["actors"])
               and any(a.endswith("/target_bulb/Bulb") for a in p["actors"]))


def execute(sim, cfg, scene, plan, label, chunk, guard=False, shift=0., onset=0):
    status = sim.reset(seed=cfg["seed"], initial_pose=[*BASE, 0., 0., 0., 1.])
    dt = status["dt"]
    surface = 12. + .4*scene[1]
    k, limit = cfg["contact_stiffness_n_mm"], cfg["force_limit_n"]
    # Map the nominal fully pressed goal to the chapter 7 grasp point.
    z0 = 563. - surface - cfg["nominal_force_n"]/k
    observed = sim.data["/joint_states"]
    q = [observed.position[observed.name.index(name)] for name in ACTIVE_JOINT_NAMES]
    ik = FlightArmKinematics()
    ik.set_pitch_offset(sim.data["/arm/ee_pos"].data[3]-ik.forward_raw(q).pitch)
    # Seed the same wind-up IK branch as the chapter 7 Cartesian approach.
    joints = np.array([0., .5056, .3285, .8896, 1.57])

    def send(x, z, angle, grip):
        nonlocal joints
        pitch = .95 + np.deg2rad(angle)
        goal = EndEffectorPose(float(x/1000.), .2, float((z0+z)/1000.), pitch, 1.57)
        joints = ik.solve_continuous(goal, joints)
        message = JointState()
        message.name = [*ACTIVE_JOINT_NAMES, "gripper"]
        message.position = [*joints.tolist(), float(grip)]
        sim.publish("/joint_command", message)

    def measure():
        tcp = sim.data["/arm/ee_pos"].data
        task = sim.data["/task/states"]
        if not task["platform_locked"]:
            raise RuntimeError("The generated approach requires the anchored base")
        frame = sim.data["/contact/states"]
        measured = np.array([tcp[0]*1000., tcp[2]*1000.-z0])
        force = load(frame)
        peak = max(load(r) for r in sim.samples if r["episode_id"] == frame["episode_id"])
        if not np.isfinite([*measured, force, peak, task["progress_deg"]]).all():
            raise RuntimeError("Non-finite ROS feedback")
        return measured, force, peak, float(task["progress_deg"])

    # The gripper starts open. Settle once and then stream all generated targets.
    previous = np.array([.6*scene[0], 0.])
    send(*previous, 0., 1.)
    for _ in range(5):
        sim.step(round(.4 / dt))
    actual, force, _, angle = measure()
    if np.linalg.norm(actual-previous) > 5:
        raise RuntimeError(f"Initial TCP error (mm): {actual-previous}")
    records = []
    grip = 1.
    twist = 0.
    initial_angle = None
    close_tick = round(.66 * len(plan)) - 1

    def advance(phase, duration):
        nonlocal actual, force, angle
        status = sim.step(round(duration/dt))
        actual, force, peak, angle = measure()
        turn = initial_angle-angle if initial_angle is not None else 0.
        records.append(dict(label=label, episode=status["episode_id"], step=status["step"],
                            t_s=status["step"]*dt, phase=phase, tick=i+1, chunk=chunk, guard=int(guard),
                            plan_x_mm=x, plan_z_mm=z, plan_deg=desired_angle, drift_mm=bias,
                            feedback_x_mm=correction[0], feedback_z_mm=correction[1],
                            prefilter_mm=before, prediction_n=prediction, blocked=int(phase=="action" and blocked),
                            sent_x_mm=target_x, sent_z_mm=sent, sent_pitch_rad=.95+np.deg2rad(twist),
                            grip=grip, actual_x_mm=actual[0], actual_z_mm=actual[1],
                            force_n=force, peak_n=peak, rotation_deg=turn))

    for i, (x, z, desired_angle) in enumerate(plan):
        bias = shift if i >= onset else 0.
        if i % chunk == 0:
            # Synchronize tracking correction and the injected frame displacement
            # only at chunk boundaries. Within a chunk the compensation is stale.
            correction = np.clip(.2*(previous-actual), -.25, .25)
            correction[1] -= bias
        target_x = np.clip(x + correction[0], -6., 6.)
        before = z + correction[1] + bias
        # Conservative static indentation proxy, kept separate from measured
        # gripper-bulb load. A high measured force also vetoes further advance.
        prediction = max(0., (before-surface)*k)
        blocked = guard and max(force, prediction) > limit
        sent = before
        if blocked:
            sent = min(sent, surface+.95*limit/k)
            if force > limit:
                sent = min(sent, actual[1]-.25)
        sent = np.clip(sent, -1., 16.)
        if initial_angle is not None and force >= 30 and not (guard and force > limit):
            twist = float(np.clip(desired_angle, 0., np.rad2deg(.62)))
        send(target_x, sent, twist, grip)
        advance("action", .08 if i <= close_tick else .16)
        previous = np.array([x, z])
        # Closing the fingers takes longer than one command interval. Keep the
        # generated target fixed and await sustained measured load before turning.
        if i == close_tick and abs(actual[0]) <= 3. and actual[1] >= surface-1.:
            grip = -1.
            send(target_x, sent, twist, grip)
            for _ in range(25):
                advance("close", .1)
                if all(r["phase"] == "close" and r["force_n"] >= 30 for r in records[-3:]):
                    initial_angle = angle
                    break
    advance("settle", .4)
    peak = max(r["peak_n"] for r in records)
    hit = any(5 <= r["actual_z_mm"] <= 7.5 and abs(r["actual_x_mm"]) < 1.45 for r in records)
    turn = records[-1]["rotation_deg"]
    success = not hit and peak <= limit and turn > cfg["success_deg"] and abs(actual[0]) <= 1.1 and force >= 30
    return dict(label=label, chunk=chunk, guard=int(guard), collision=int(hit),
                blocked=sum(r["blocked"] for r in records), peak_n=peak, final_n=force,
                rotation_deg=turn, success=int(success)), records


def compare(args, cfg, scene, cases, out):
    from common.lab import plt, save_csv

    results, samples = [], []
    with Session(attach=args.attach, headless=args.headless, arm_position=BASE) as sim:
        pub = sim.node.create_publisher(JointState, "/joint_command", 10)
        sim.pubs["/joint_command"] = pub
        sim._wait(lambda: pub.get_subscription_count() == 1, 8, "joint command subscriber")
        for case in cases:
            result, trace = execute(sim, cfg, scene, **case)
            results.append(result)
            samples.extend(trace)

    save_csv(out/"live.csv", samples)
    save_csv(out/"live_summary.csv", results)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for r in results:
        rows = [p for p in samples if p["label"] == r["label"]]
        blocked = [p for p in rows if p["blocked"]]
        for ax, x, y in zip(axes, ["actual_x_mm", "t_s", "t_s"], ["actual_z_mm", "force_n", "rotation_deg"]):
            ax.plot([p[x] for p in rows], [p[y] for p in rows], label=r["label"])
            if blocked:
                ax.scatter([p[x] for p in blocked], [p[y] for p in blocked], marker="x", c="#222", zorder=5)
    axes[0].fill_between([-1.45, 1.45], 5, 7.5, color="#ddae55", alpha=.45)
    axes[0].set(title="实测 TCP 轨迹", xlabel="侧向 (mm)", ylabel="推进 (mm)")
    axes[0].legend()
    axes[1].set(title="夹爪与灯泡法向力", xlabel="仿真时间 (s)", ylabel="接触力 (N)")
    axes[2].set(title="夹持后灯泡松动量", xlabel="仿真时间 (s)", ylabel="转角 (°)")
    axes[2].axhline(cfg["success_deg"], color="#777", ls="--", lw=1)
    fig.savefig(out/"live.png", dpi=150)
    plt.close(fig)
    return results
