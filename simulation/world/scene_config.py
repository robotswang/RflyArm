"""Bindings for the Rflyarm entities authored in the collected stage."""

from rflyarm.core.assets import REPO_ROOT as REPO_ROOT, WORLD_DIR

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg

from simulation.robot.spec import (
    ARM_DRIVE_DAMPING,
    ARM_DRIVE_STIFFNESS,
    GRIPPER_MAX_ANGLE_RAD,
)


# The newly collected stage is self-contained and includes the environment,
# Rflyarm, room textures, bulbs, and camera under their final prim paths.
COLLECTED_WORLD_DIR = WORLD_DIR
WORLD_STAGE_USD = COLLECTED_WORLD_DIR / "World0.usd"
RFLYARM_PRIM_PATH = "/World/layout/rflyarm"
RFLYARM_BODY_PRIM_PATH = f"{RFLYARM_PRIM_PATH}/Geometry/world/flight_base"
ROTOR_VISUALS_ROOT = f"{RFLYARM_BODY_PRIM_PATH}/RotorVisuals"
# The collected stage was authored with the visual shell just touching the
# floor at this root height.  Its guide/convex-hull collision mesh extends
# 21.34 mm below that visual datum, however, so using the authored value lets
# the collision shape start inside the ground plane and can generate a large
# contact impulse when the platform lock is released.
FLIGHT_AUTHORED_ROOT_Z_M = 0.3232985734939575
FLIGHT_AUTHORED_COLLISION_MIN_Z_M = -0.021342486143112183
# Keep the requested initial root position exactly at 0.345 m.  With the
# measured collision minimum above, this leaves approximately 0.359 mm to the
# z=0 ground plane.
FLIGHT_INITIAL_ROOT_Z_M = 0.345

# The public ROS gripper position is normalized, while the articulation is
# authored in physical radians.  Initialise it directly at the open angle so
# the first state exposed by Isaac Lab is already stable; the runtime
# controller does not need to introduce a first-frame target jump.
FLIGHT_INITIAL_GRIPPER_ANGLE_RAD = GRIPPER_MAX_ANGLE_RAD
FLIGHT_GRIPPER_JOINT_POSITIONS = {
    "gripper_joint_r1": +FLIGHT_INITIAL_GRIPPER_ANGLE_RAD,
    "gripper_joint_r2": -FLIGHT_INITIAL_GRIPPER_ANGLE_RAD,
    "gripper_joint_r3": -FLIGHT_INITIAL_GRIPPER_ANGLE_RAD,
    "gripper_joint_l1": -FLIGHT_INITIAL_GRIPPER_ANGLE_RAD,
    "gripper_joint_l2": +FLIGHT_INITIAL_GRIPPER_ANGLE_RAD,
    "gripper_joint_l3": +FLIGHT_INITIAL_GRIPPER_ANGLE_RAD,
}
# Isaac Lab requires non-overlapping regular expressions in an initial-state
# mapping.  Keep every non-gripper joint at zero while assigning the six
# gripper coordinates above explicitly.
FLIGHT_NON_GRIPPER_JOINT_PATTERN = (
    r"^(?!gripper_joint_(?:r1|r2|r3|l1|l2|l3)$).*$"
)

if not WORLD_STAGE_USD.is_file():
    raise FileNotFoundError(f"Collected stage not found: {WORLD_STAGE_USD}")


@configclass
class RflyarmSceneCfg(InteractiveSceneCfg):
    """Bind Isaac Lab handles to entities already present in ``World0.usd``."""

    # Bind tensor views only to the ceiling bulb already authored in the stage.
    ceiling_socket = RigidObjectCfg(
        prim_path="/World/layout/target_bulb/Socket",
        spawn=None,
    )

    ceiling_bulb = RigidObjectCfg(
        prim_path="/World/layout/target_bulb/Bulb",
        spawn=None,
    )

    rflyarm = ArticulationCfg(
        prim_path=RFLYARM_PRIM_PATH,
        spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(
            # The collected stage has the FLU-normalized vehicle authored at
            # this pose, with its lowest collision surface at z=0.
            pos=(0.0, 0.0, FLIGHT_INITIAL_ROOT_Z_M),
            rot=(0.0, 0.0, 0.0, 1.0),
            joint_pos={
                FLIGHT_NON_GRIPPER_JOINT_PATTERN: 0.0,
                **FLIGHT_GRIPPER_JOINT_POSITIONS,
            },
        ),
        actuators={
            # Auxiliary flight-frame mechanisms stay rigid.  The serial arm
            # and gripper each receive their own position actuators below.
            # The arm's passive joints must be excluded as well: this rigid
            # drive would otherwise fight the fixed-tendon and mimic
            # constraints that already resolve them.
            "flight_only_joint_locks": ImplicitActuatorCfg(
                joint_names_expr=[
                    "^(?!gripper_joint_)(?!arm_joint[1-6]$)"
                    "(?!joint_wrist[12]$)(?!joint_fore[123]$).*$"
                ],
                joint_effort_limit=10000.0,
                stiffness=10000.0,
                damping=1000.0,
            ),
            # Five actuated joints.  arm_joint4 is omitted because a fixed
            # tendon couples it to arm_joint2 and arm_joint3.
            "flight_arm": ImplicitActuatorCfg(
                joint_names_expr=["^arm_joint[123]$", "^arm_joint[56]$"],
                joint_effort_limit=500.0,
                stiffness=ARM_DRIVE_STIFFNESS,
                damping=ARM_DRIVE_DAMPING,
            ),
            # Match the original gripper topology: r1 is the sole driven
            # master and the remaining five joints are PhysX mimic followers
            # authored in rflyarm_flu.usda.
            "flight_gripper": ImplicitActuatorCfg(
                joint_names_expr=["^gripper_joint_r1$"],
                joint_effort_limit=10_000_000.0,
                stiffness=200.0,
                damping=5.0,
            ),
        },
    )

    hand_camera = CameraCfg(
        # The launcher recreates this runtime sensor from the stable
        # configuration below, then drives it from the physical arm_link6 body.
        prim_path="/World/hand_camera",
        update_period=1.0 / 50.0,
        # Keep the reported camera pose synchronized with the explicitly
        # driven world transform instead of returning the initialization pose.
        update_latest_camera_pose=True,
        height=480,
        width=640,
        # Keep a color AOV active. A depth-only RTX render product switches
        # Kit into its global "No Rendering" mode and blacks out the viewport.
        renderer_cfg=IsaacRtxRendererCfg(),
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=10.5,
            focus_distance=0.4,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 2.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, -0.1, 0.0),
            rot=(-0.2588190451, 0.0, 0.0, 0.9659258263),
            convention="ros",
        ),
    )

    head_camera = CameraCfg(
        # Fixed on the physical flight platform and published as the head camera.
        prim_path="/World/head_camera",
        update_period=1.0 / 50.0,
        update_latest_camera_pose=True,
        height=480,
        width=640,
        renderer_cfg=IsaacRtxRendererCfg(),
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=10.5,
            focus_distance=0.4,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 2.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.5, 0.0, 0.5),
            # Aim the ROS camera optical axis (+Z) from the mount point back to the flight-platform center.
            rot=(-0.5736348500, -0.5736348500, 0.4134526080, 0.4134526080),
            convention="ros",
        ),
    )
