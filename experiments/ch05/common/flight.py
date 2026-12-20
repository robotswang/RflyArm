"""Synchronized flight controls for the two Chapter 5 demonstrations."""
from geometry_msgs.msg import PoseStamped, TwistStamped
import numpy as np
from scipy.spatial.transform import Rotation


def socket(sim):
    obj = next(obj for obj in sim.data["/ground_truth/objects"]["objects"]
               if obj["id"] == "ceiling_socket")
    return np.asarray(obj["position_m"]), Rotation.from_quat(obj["orientation_xyzw"])


def takeoff(sim, cfg, origin):
    status = sim.reset(seed=cfg["seed"], initial_pose=[*map(float, origin), 0., 0., 0., 1.])
    ticks = round(cfg["dt_s"]/status["dt"])
    if not 1 <= ticks <= 40 or abs(ticks*status["dt"] - cfg["dt_s"]) > 1e-8:
        raise ValueError("Choose a sample period matching 1 to 40 physics ticks")
    sim.publish("/task/command", {"action": "takeoff"})
    sim.step(1)
    if not sim.data["/task/states"]["takeoff_enabled"]:
        raise RuntimeError("Takeoff not acknowledged")
    hold = PoseStamped()
    hold.header.frame_id = "map"
    hold.header.stamp = sim.data["/drone/pose"].header.stamp
    hold.pose.position.x, hold.pose.position.y, hold.pose.position.z = map(float, origin)
    hold.pose.orientation.w = 1.
    sim.publish("/drone/cmd_pose", hold)
    sim.step(round(.65/status["dt"]))
    return ticks


def state(sim):
    pose = sim.data["/drone/pose"].pose
    p, q = pose.position, pose.orientation
    v = sim.data["/drone/velocity"].twist.linear
    attitude = Rotation.from_quat([q.x, q.y, q.z, q.w])
    thrust = sim.data["/drone/rotor_states"]["thrust_n"]
    task = sim.data["/task/states"]
    if len(thrust) != 6 or task["angular_limit_latched"] or task["platform_locked"]:
        raise RuntimeError("Unexpected flight state or missing rotor data")
    telemetry = dict(episode=sim.status["episode_id"], step=sim.status["step"],
                     x_m=p.x, y_m=p.y, z_m=p.z, vx_mps=v.x, vy_mps=v.y, vz_mps=v.z,
                     rotor_n=sum(thrust), yaw_rad=attitude.as_euler("xyz")[2])
    if not np.isfinite(list(telemetry.values())).all() or p.z < .4:
        raise RuntimeError("Invalid flight telemetry")
    return np.array([p.x, p.y, p.z]), telemetry


def advance(sim, ticks, row, velocity, yaw_rate=0.):
    msg = TwistStamped()
    msg.header.frame_id = "map"
    msg.header.stamp = sim.data["/drone/pose"].header.stamp
    v = msg.twist.linear
    v.x, v.y, v.z = map(float, velocity)
    msg.twist.angular.z = float(yaw_rate)
    row.update(cmd_vx=v.x, cmd_vy=v.y, cmd_vz=v.z, cmd_yaw_rate=float(yaw_rate))
    sim.publish("/drone/cmd_vel", msg)
    sim.step(ticks)
