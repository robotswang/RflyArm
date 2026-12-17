# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""USD spawners for both RFlyArm tasks. Only free flight enables nested contact reports."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.app import get_settings_manager
from isaaclab.utils import replace


RFLYARM_MAX_JOINT_VELOCITY_RAD_S = 5.0
RFLYARM_JOINT_ARMATURE = {
    "arm_joint1": 5.0,
    "arm_joint2": 8.0,
    "arm_joint3": 4.0,
    "arm_joint4": 1.0,
    "arm_joint5": 0.3,
    "arm_joint6": 0.3,
    "gripper_joint_r1": 0.1,
    "gripper_joint_r2": 0.1,
    "gripper_joint_r3": 0.1,
    "gripper_joint_l1": 0.1,
    "gripper_joint_l2": 0.1,
    "gripper_joint_l3": 0.1,
}

BULB_MASS_KG = 0.1
BULB_JOINT_NAME = "ceiling_screw_joint"


def _enable_link_contacts(stage, prim_path: str) -> None:
    from pxr import PhysxSchema, Usd, UsdPhysics

    # The source asset stores articulation links as nested USD prims.  Isaac
    # Lab's generic contact activation intentionally stops descending after the
    # first rigid body, so explicitly enable reports on every nested link here.
    # This authors only the spawned stage; the read-only source USD is untouched.
    robot_prim = stage.GetPrimAtPath(prim_path)
    for body_prim in Usd.PrimRange(robot_prim):
        if body_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_api = PhysxSchema.PhysxRigidBodyAPI.Apply(body_prim)
            rigid_api.CreateSleepThresholdAttr().Set(0.0)
            contact_api = PhysxSchema.PhysxContactReportAPI.Apply(body_prim)
            contact_api.CreateThresholdAttr().Set(0.0)


def spawn_rflyarm(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    *,
    free_flight: bool,
    **kwargs,
):
    """Spawn the configured robot and restore its joint armature and velocity limits."""

    # SimulationCfg no longer owns rendering or Carb settings in Lab 3.1.
    # Limit PhysX tensor matching to rigid links before the scene creates views.
    settings = get_settings_manager()
    settings.set("/physics/tensors/recursiveLeafPatternMatch", False)
    if not free_flight:
        settings.set("/rtx/translucency/enabled", True)

    expected_fixed = not free_flight
    if cfg.fix_root_link != expected_fixed:
        raise ValueError(f"RFlyArm root fixation must match the task: fix_root_link={expected_fixed}")

    prim = sim_utils.spawn_from_usd(
        prim_path,
        cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )

    from pxr import PhysxSchema

    stage = sim_utils.get_current_stage()
    if free_flight:
        _enable_link_contacts(stage, prim_path)

    max_velocity_deg_s = math.degrees(RFLYARM_MAX_JOINT_VELOCITY_RAD_S)
    for joint_name, armature in RFLYARM_JOINT_ARMATURE.items():
        joint_path = f"{prim_path}/Physics/{joint_name}"
        joint_prim = stage.GetPrimAtPath(joint_path)
        if not joint_prim.IsValid():
            raise RuntimeError(f"RFlyArm joint is missing: {joint_path}")
        joint_api = PhysxSchema.PhysxJointAPI.Apply(joint_prim)
        joint_api.CreateArmatureAttr().Set(float(armature))
        joint_api.CreateMaxJointVelocityAttr().Set(max_velocity_deg_s)

    return prim


def spawn_ceiling_bulb(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the socket/bulb asset and author its passive screw articulation."""

    # The asset gains its root below, after the Socket and Bulb are composed.
    # Defer both properties and fixation until the root API exists.
    if cfg.articulation_props is None or cfg.fix_root_link is not True:
        raise ValueError("The ceiling socket must remain fixed in both tasks")
    base_cfg = replace(cfg, articulation_props=None, fix_root_link=None)
    prim = sim_utils.spawn_from_usd(
        prim_path,
        base_cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )

    from pxr import Gf, Sdf, UsdPhysics

    stage = sim_utils.get_current_stage()
    socket_path = f"{prim_path}/Socket"
    bulb_path = f"{prim_path}/Bulb"
    joint_path = f"{prim_path}/{BULB_JOINT_NAME}"

    socket_prim = stage.GetPrimAtPath(socket_path)
    bulb_prim = stage.GetPrimAtPath(bulb_path)
    if not socket_prim.IsValid() or not bulb_prim.IsValid():
        raise RuntimeError(f"Incomplete target bulb asset under: {prim_path}")
    if not socket_prim.HasAPI(UsdPhysics.RigidBodyAPI) or not bulb_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError("Target bulb Socket and Bulb must both be rigid bodies")

    UsdPhysics.RigidBodyAPI(socket_prim).CreateKinematicEnabledAttr().Set(False)
    UsdPhysics.ArticulationRootAPI.Apply(socket_prim)

    mass_api = (
        UsdPhysics.MassAPI(bulb_prim)
        if bulb_prim.HasAPI(UsdPhysics.MassAPI)
        else UsdPhysics.MassAPI.Apply(bulb_prim)
    )
    mass_api.CreateMassAttr().Set(BULB_MASS_KG)

    joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(socket_path)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(bulb_path)])
    joint.CreateAxisAttr(UsdPhysics.Tokens.z)
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLowerLimitAttr().Set(-180.0)
    joint.CreateUpperLimitAttr().Set(0.0)
    joint.CreateCollisionEnabledAttr(False)
    joint.CreateJointEnabledAttr(True)

    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr(UsdPhysics.Tokens.force)
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(1.0)
    drive.CreateMaxForceAttr(1000.0)
    drive.CreateTargetVelocityAttr(0.0)

    sim_utils.apply_articulation_root_properties(
        socket_path, [cfg.articulation_props], stage=stage, fix_root_link=cfg.fix_root_link
    )
    return prim


__all__ = [
    "BULB_JOINT_NAME",
    "BULB_MASS_KG",
    "RFLYARM_JOINT_ARMATURE",
    "RFLYARM_MAX_JOINT_VELOCITY_RAD_S",
    "spawn_ceiling_bulb",
    "spawn_rflyarm",
]
