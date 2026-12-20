"""Commands for the Chapter 3 experiments. Coordinates in map unless specified."""
from geometry_msgs.msg import TwistStamped, PoseStamped
import numpy as np
from scipy.spatial.transform import Rotation


def prepare(sim, cfg):
    xyz=cfg["start_m"]
    status=sim.reset(seed=cfg["seed"], initial_pose=[*xyz,0.,0.,0.,1.])
    sim.publish("/task/command", {"action":"takeoff"})
    sim.step(1)
    if not sim.data["/task/states"]["takeoff_enabled"]:
        raise RuntimeError("Takeoff not acknowledged")
    hold=PoseStamped()
    hold.header.frame_id="map"
    hold.header.stamp=sim.data["/drone/pose"].header.stamp
    hold.pose.position.x,hold.pose.position.y,hold.pose.position.z=map(float,xyz)
    hold.pose.orientation.w=1.
    sim.publish("/drone/cmd_pose",hold)
    sim.step(cfg["settle_steps"])
    return status["dt"]


def send_velocity(sim, vy):
    msg=TwistStamped()
    msg.header.frame_id="map"
    msg.header.stamp=sim.data["/drone/pose"].header.stamp
    msg.twist.linear.y=float(vy)
    sim.publish("/drone/cmd_vel",msg)


def state(sim):
    pose=sim.data["/drone/pose"].pose
    quat=pose.orientation
    vel=sim.data["/drone/velocity"].twist.linear
    rotor=sim.data["/drone/rotor_states"]
    if len(rotor["thrust_n"])!=6 or sim.data["/task/states"]["angular_limit_latched"] or pose.position.z<.4:
        raise RuntimeError("Flight envelope exceeded or incomplete rotor data")
    return (pose.position.y,vel.y,
            Rotation.from_quat([quat.x,quat.y,quat.z,quat.w]).as_euler("xyz",degrees=True)[0],
            np.array(rotor["thrust_n"]),any(rotor["saturated"]))
