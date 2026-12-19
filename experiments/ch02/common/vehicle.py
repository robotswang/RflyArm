"""Quasi-static mass budget from RflyArm's inertial tree in flight_base FLU."""

from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from rflyarm.core.assets import URDF_PATH
from rflyarm.core.robot_spec import (
    GRIPPER_JOINT_NAMES, GRIPPER_POSITION_SIGNS, gripper_normalized_to_angle_rad,
)
from simulation.robot.arm_kinematics import FlightArmKinematics

ARM = FlightArmKinematics()
MODEL = ET.parse(URDF_PATH)


def xyz(element, key="xyz"):
    return np.fromstring(element.get(key, "0 0 0"), sep=" ")


def mass_model(q, soft_tool=None, grip=0.0):
    """Aggregate first moments in metres; q is [q1, q2, q3, q5, q6] in radians."""
    if not np.all((ARM.lower_limits <= q) & (q <= ARM.upper_limits)):
        raise ValueError("Active joint outside RflyArm limits")
    q1, q2, q3, q5, q6 = q
    angles = {f"arm_joint{i}": a for i, a in enumerate((q1, q2, q3, q3-q2, q5, q6), 1)}
    # Fixed-tendon and mimic constraints in rflyarm_flu.usda, idealized with no stretch.
    angles.update(joint_wrist1=q2, joint_wrist2=q2-q3, joint_fore1=q2-q3,
                  joint_fore2=-q3, joint_fore3=-q2)
    for name, sign in zip(GRIPPER_JOINT_NAMES, GRIPPER_POSITION_SIGNS):
        angles[name] = sign * gripper_normalized_to_angle_rad(grip)

    poses = {"flight_base": (np.diag([1., -1., -1.]), np.zeros(3))}
    for joint in MODEL.findall("joint"):
        child = joint.find("child").get("link")
        if child == "flight_base":
            continue
        parent_R, parent_p = poses[joint.find("parent").get("link")]
        origin = joint.find("origin")
        frame = parent_R @ Rotation.from_euler("xyz", xyz(origin, "rpy")).as_matrix()
        angle = angles.get(joint.get("name"), 0.)
        if angle:
            axis = xyz(joint.find("axis"))
            frame = frame @ Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix()
        poses[child] = frame, parent_p + parent_R @ xyz(origin)

    rot, pos = poses["arm_link6"]
    if not np.allclose(np.column_stack([rot, pos]), ARM.forward_link6_matrix(q)[:3], atol=1e-8):
        raise RuntimeError("URDF pose and RflyArm kinematics disagree")
    modules = {"flight": 0., "arm": 0., "tool": 0.}
    first = np.zeros(3)
    for link in MODEL.findall("link"):
        name = link.get("name")
        inertia = link.find("inertial")
        if inertia is None:
            continue
        if name.startswith("gripper_") and soft_tool is not None:
            continue
        group = "tool" if name.startswith("gripper_") else "arm" if name.startswith("arm_") else "flight"
        m = float(inertia.find("mass").get("value"))
        R, p = poses[name]
        modules[group] += m
        first += m * (p + R @ xyz(inertia.find("origin")))
    if soft_tool is not None:
        modules["tool"] = float(soft_tool["mass_kg"])
        first += modules["tool"] * (pos + rot @ np.asarray(soft_tool["local_com_m"]))
    mass = sum(modules.values())
    return {"mass": mass, "com": first / mass, "modules": modules}
