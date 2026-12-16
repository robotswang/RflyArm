"""Compose and validate the authored scene on Kit's clean runtime stage."""

from __future__ import annotations

import math

from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

from simulation.robot.spec import ACTIVE_JOINT_NAMES
from simulation.world.ceiling_bulb import CEILING_BULB_PATH, CEILING_SOCKET_PATH
from simulation.world.scene_config import (
    FLIGHT_INITIAL_ROOT_Z_M,
    RFLYARM_BODY_PRIM_PATH,
    RFLYARM_PRIM_PATH,
    ROTOR_VISUALS_ROOT,
    WORLD_STAGE_USD,
)


REQUIRED_LAYOUT_PRIM_PATHS = (
    "/World/layout",
    RFLYARM_PRIM_PATH,
    RFLYARM_BODY_PRIM_PATH,
    ROTOR_VISUALS_ROOT,
    CEILING_SOCKET_PATH,
    CEILING_BULB_PATH,
)
GROUND_COLLISION_PRIM_PATH = "/World/layout/SimpleRoom/GroundPlane/CollisionPlane"

# The collected Rflyarm USD was imported without the articulation tuning that
# kept the gripper stable in c5525a0 ("fourteenth commit").  In particular, the
# tiny finger inertias were left with zero joint armature and no joint-velocity
# bound.  A force-limited close could therefore accelerate the fingers hard
# enough for the contact impulse to excite every arm joint.  Restore the proven
# values on the runtime composition layer rather than editing the collected USD
# asset in place.
RFLYARM_SOLVER_POSITION_ITERATIONS = 8
RFLYARM_SOLVER_VELOCITY_ITERATIONS = 0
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


def validate_required_prims(stage) -> None:
    """Fail early when the collected layout no longer matches the runtime contract."""

    missing = [
        prim_path
        for prim_path in REQUIRED_LAYOUT_PRIM_PATHS
        if not stage.GetPrimAtPath(prim_path).IsValid()
    ]
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(f"Collected scene is missing required prims: {joined}")


def report_initial_ground_clearance(stage) -> None:
    """Report the authored collision gap between the vehicle and floor."""

    vehicle_prim = stage.GetPrimAtPath(RFLYARM_BODY_PRIM_PATH)
    ground_prim = stage.GetPrimAtPath(GROUND_COLLISION_PRIM_PATH)
    if not vehicle_prim.IsValid() or not ground_prim.IsValid():
        return
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide],
    )
    vehicle_range = cache.ComputeWorldBound(vehicle_prim).ComputeAlignedRange()
    ground_range = cache.ComputeWorldBound(ground_prim).ComputeAlignedRange()
    vehicle_min_z = float(vehicle_range.GetMin()[2])
    ground_top_z = float(ground_range.GetMax()[2])
    clearance = vehicle_min_z - ground_top_z
    level = "OK" if clearance >= 0.0 else "WARNING"
    print(
        f"[Rflyarm] initial ground clearance ({level}): "
        f"vehicle_min_z={vehicle_min_z:.6f} m, "
        f"ground_top_z={ground_top_z:.6f} m, "
        f"gap={clearance:.6f} m"
    )


def configure_rflyarm_articulation_physics(
    stage,
    *,
    arm_max_joint_velocity_rad_s: float | None = None,
) -> None:
    """Restore the stable articulation settings from the fourteenth commit."""

    if arm_max_joint_velocity_rad_s is not None:
        arm_max_joint_velocity_rad_s = float(arm_max_joint_velocity_rad_s)
        if (
            not math.isfinite(arm_max_joint_velocity_rad_s)
            or arm_max_joint_velocity_rad_s <= 0.0
        ):
            raise ValueError(
                "arm_max_joint_velocity_rad_s must be finite and positive"
            )
        if arm_max_joint_velocity_rad_s > RFLYARM_MAX_JOINT_VELOCITY_RAD_S:
            raise ValueError(
                "arm_max_joint_velocity_rad_s cannot exceed the repository "
                f"default {RFLYARM_MAX_JOINT_VELOCITY_RAD_S} rad/s"
            )

    root_prim = stage.GetPrimAtPath(RFLYARM_BODY_PRIM_PATH)
    if not root_prim.IsValid() or not root_prim.HasAPI(
        UsdPhysics.ArticulationRootAPI
    ):
        raise RuntimeError(
            f"Rflyarm articulation root is invalid: {RFLYARM_BODY_PRIM_PATH}"
        )

    articulation_api = PhysxSchema.PhysxArticulationAPI.Apply(root_prim)
    articulation_api.CreateSolverPositionIterationCountAttr().Set(
        RFLYARM_SOLVER_POSITION_ITERATIONS
    )
    articulation_api.CreateSolverVelocityIterationCountAttr().Set(
        RFLYARM_SOLVER_VELOCITY_ITERATIONS
    )

    joint_root = f"{RFLYARM_PRIM_PATH}/Physics"
    for joint_name, armature in RFLYARM_JOINT_ARMATURE.items():
        joint_path = f"{joint_root}/{joint_name}"
        joint_prim = stage.GetPrimAtPath(joint_path)
        if not joint_prim.IsValid():
            raise RuntimeError(f"Rflyarm physics joint is missing: {joint_path}")
        joint_api = PhysxSchema.PhysxJointAPI.Apply(joint_prim)
        joint_api.CreateArmatureAttr().Set(float(armature))
        joint_velocity_rad_s = RFLYARM_MAX_JOINT_VELOCITY_RAD_S
        # Cap only the five commanded coordinates.  arm_joint4 is a passive
        # tendon coordinate whose velocity can be the sum of two commanded
        # joints; applying the single-joint cap to it would fight the tendon.
        if (
            arm_max_joint_velocity_rad_s is not None
            and joint_name in ACTIVE_JOINT_NAMES
        ):
            joint_velocity_rad_s = arm_max_joint_velocity_rad_s
        joint_api.CreateMaxJointVelocityAttr().Set(
            math.degrees(joint_velocity_rad_s)
        )

    effective_arm_ceiling = (
        RFLYARM_MAX_JOINT_VELOCITY_RAD_S
        if arm_max_joint_velocity_rad_s is None
        else arm_max_joint_velocity_rad_s
    )

    print(
        "[Rflyarm] restored fourteenth-commit articulation tuning: "
        f"solver={RFLYARM_SOLVER_POSITION_ITERATIONS}/"
        f"{RFLYARM_SOLVER_VELOCITY_ITERATIONS}, "
        f"actuated_arm_max_joint_velocity={effective_arm_ceiling:.3f} rad/s, "
        f"gripper_max_joint_velocity={RFLYARM_MAX_JOINT_VELOCITY_RAD_S:.1f} rad/s, "
        f"joint_armatures={len(RFLYARM_JOINT_ARMATURE)}"
    )


def compose_scene_layout(
    stage,
    *,
    arm_max_joint_velocity_rad_s: float | None = None,
) -> None:
    """Reference only authored layout data, excluding saved Kit runtime state."""

    if not WORLD_STAGE_USD.is_file():
        raise FileNotFoundError(f"Collected stage not found: {WORLD_STAGE_USD}")
    for camera_path in ("/World/hand_camera", "/World/head_camera"):
        if stage.GetPrimAtPath(camera_path).IsValid():
            raise RuntimeError(
                f"Runtime stage already contains {camera_path} before CameraCfg setup"
            )

    UsdGeom.Xform.Define(stage, "/World")
    layout = UsdGeom.Xform.Define(stage, "/World/layout").GetPrim()
    reference_added = layout.GetReferences().AddReference(
        str(WORLD_STAGE_USD), "/World/layout"
    )
    if not reference_added:
        raise RuntimeError(
            f"Failed to reference /World/layout from collected stage: {WORLD_STAGE_USD}"
        )

    # Keep the authored USD pose, Isaac Lab initial state, and the platform
    # lock frame consistent.  The visual model was authored at z=0.3233 m,
    # but its guide collision hull penetrates the z=0 floor by 21.34 mm.
    # The startup root is fixed at 0.345 m per the runtime contract.  With the
    # measured collision hull this leaves approximately 0.359 mm of positive
    # clearance to the ground plane.
    rflyarm = stage.GetPrimAtPath(RFLYARM_PRIM_PATH)
    xformable = UsdGeom.Xformable(rflyarm)
    translate_ops = [
        op
        for op in xformable.GetOrderedXformOps()
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
    ]
    if len(translate_ops) != 1:
        raise RuntimeError(
            f"Expected one translate op on {RFLYARM_PRIM_PATH}, "
            f"found {len(translate_ops)}"
        )
    authored_translate = translate_ops[0].Get()
    translate_ops[0].Set(
        Gf.Vec3d(
            float(authored_translate[0]),
            float(authored_translate[1]),
            float(FLIGHT_INITIAL_ROOT_Z_M),
        )
    )
    validate_required_prims(stage)
    configure_rflyarm_articulation_physics(
        stage,
        arm_max_joint_velocity_rad_s=arm_max_joint_velocity_rad_s,
    )
    report_initial_ground_clearance(stage)
