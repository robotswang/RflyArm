"""Anchored, contact-confirmed twist in the standard Isaac Sim scene."""
import math

import numpy as np
from sensor_msgs.msg import JointState

from simulation.robot.arm_kinematics import EndEffectorPose, FlightArmKinematics
from simulation.robot.spec import ACTIVE_JOINT_NAMES


def normal_load(frame):
    return sum(h["normal_force_n"] for h in frame["contacts"]
               if any("gripper" in actor.lower() for actor in h["actors"])
               and any(actor.endswith("/target_bulb/Bulb") for actor in h["actors"]))


class Twist:
    """Map the learned, dimensionless actions to wrist increments and gripper travel."""

    def __init__(self, sim, cfg):
        self.sim, self.cfg = sim, cfg
        pub = sim.node.create_publisher(JointState, "/joint_command", 10)
        sim.pubs["/joint_command"] = pub
        sim._wait(lambda: pub.get_subscription_count() == 1, 8, "joint command subscriber")
        self.ik = FlightArmKinematics()

    def send(self, z, opening):
        target = EndEffectorPose(0., .2, z, self.pitch, 1.57)
        self.joints = self.ik.solve_continuous(target, self.joints)
        msg = JointState()
        msg.name = [*ACTIVE_JOINT_NAMES, "gripper"]
        msg.position = [*self.joints.tolist(), float(opening)]
        self.sim.publish("/joint_command", msg)

    def prepare(self, seed):
        sim, cfg = self.sim, self.cfg
        status = sim.reset(seed=seed, initial_pose=[*cfg["base_m"], 0., 0., 0., 1.])
        self.ticks = round(cfg["dt_s"]/status["dt"])
        if self.ticks < 1 or abs(self.ticks*status["dt"]-cfg["dt_s"]) > 1.e-9:
            raise ValueError("dt_s must be an integer multiple of the simulation step")
        js = sim.data["/joint_states"]
        q0 = [js.position[js.name.index(name)] for name in ACTIVE_JOINT_NAMES]
        self.ik.set_pitch_offset(sim.data["/arm/ee_pos"].data[3]-self.ik.forward_raw(q0).pitch)
        self.pitch = .95
        self.joints = np.array([0., .5056, .3285, .8896, 1.57])
        # Approach with the gripper open, then confirm a real bulb contact.
        for height, opening, seconds in ((.55, 1., 2.), (.563, 1., .5), (.563, -1., 2.7)):
            self.send(height, opening)
            remaining = round(seconds/status["dt"])
            while remaining:
                count = min(100, remaining)
                sim.step(count)
                remaining -= count
        frame = sim.data["/contact/states"]
        load = normal_load(frame)
        if not sim.data["/task/states"]["platform_locked"] or load < cfg["contact_n"]:
            raise RuntimeError(f"Anchored bulb contact not confirmed ({load:.2f} N)")
        self.zero = float(sim.data["/task/states"]["progress_deg"])
        self.angle = 0.
        self.previous_load = load
        return np.array([load, 0., 0.])

    def advance(self, action, transmission=1., release=False):
        cfg, sim = self.cfg, self.sim
        grip, drive = np.clip(action, 0., 1.)
        # Throttle the command, not the measured response. The standard joint
        # bridge enforces additional axis-wise velocity limits.
        delta = math.radians(40. * drive * transmission * cfg["dt_s"])
        self.pitch = min(1.57, self.pitch + delta)
        opening = 1. if release else -.88 - .12 * grip
        self.send(.563, opening)
        status = sim.step(self.ticks)
        frame = sim.data["/contact/states"]
        if any(frame[k] != status[k] for k in ("episode_id", "step")):
            raise RuntimeError("Unsynchronized bulb feedback")
        load = normal_load(frame)
        peak = max(self.previous_load, max(normal_load(f) for f in sim.samples
                                           if f["episode_id"] == status["episode_id"]))
        self.previous_load = load
        angle = self.zero - float(sim.data["/task/states"]["progress_deg"])
        speed = (angle - self.angle) / cfg["dt_s"]
        self.angle = angle
        js = sim.data["/joint_states"]
        state = np.array([load, speed, angle])
        if not np.isfinite(state).all():
            raise RuntimeError("Non-finite ROS 2 observation")
        evidence = dict(episode_id=status["episode_id"], sim_step=status["step"],
                        pitch_ref_rad=self.pitch, pitch_rad=sim.data["/arm/ee_pos"].data[3],
                        opening_cmd=opening, opening=js.position[js.name.index("gripper")],
                        peak_n=peak, contact=int(load >= cfg["contact_n"]))
        return state, evidence
