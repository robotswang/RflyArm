# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based RFlyArm ceiling-bulb removal environment."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg, OffsetCfg
from isaaclab.utils.configclass import configclass
from isaaclab_physx.physics import PhysxCfg

from . import mdp


PARENT_REPO_ROOT = Path(__file__).resolve().parents[7]
RFLYARM_USD = PARENT_REPO_ROOT / "Collected_World/SubUSDs/rflyarm_flu.usda"
TARGET_BULB_USD = PARENT_REPO_ROOT / "Collected_World/SubUSDs/target_bulb.usd"
ROBOT_SPEC = PARENT_REPO_ROOT / "simulation/robot/spec.py"
for _asset_path in (RFLYARM_USD, TARGET_BULB_USD, ROBOT_SPEC):
    if not _asset_path.is_file():
        raise FileNotFoundError(f"Required parent-repository asset is missing: {_asset_path}")

_parent_repo = str(PARENT_REPO_ROOT)
if _parent_repo not in sys.path:
    sys.path.insert(0, _parent_repo)

from simulation.robot.spec import (  # noqa: E402
    GRIPPER_JOINT_NAMES,
    GRIPPER_POSITION_SIGNS,
)

ACTIVE_JOINT_NAMES = ["arm_joint1", "arm_joint2", "arm_joint3", "arm_joint5", "arm_joint6"]
# The USD limits are authored in degrees and converted to radians by Isaac Lab.
# They are retained here for documentation.  The action term follows Open
# Drawer and sends an unclipped position offset from q_default; joint limits
# remain enforced by the asset/PhysX articulation, without a separate
# limit-based RL termination.
ARM_JOINT_LIMITS = {
    "arm_joint1": (-math.pi, math.pi),
    "arm_joint2": (math.radians(-45.0), math.radians(30.0)),
    "arm_joint3": (math.radians(-45.0), math.radians(60.0)),
    "arm_joint5": (math.radians(-90.0), math.radians(90.0)),
    "arm_joint6": (math.radians(-90.0), math.radians(90.0)),
}
# Zero action means q_default.  As in Open Drawer, clipping is left to the
# configured RL wrapper/asset policy.
ARM_ZERO_JOINT_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0)
GRIPPER_JOINT_NAME = "gripper_joint_r1"
ACTION_CONTROLLED_JOINT_NAMES = [*ACTIVE_JOINT_NAMES, GRIPPER_JOINT_NAME]
SCREW_JOINT_NAME = "ceiling_screw_joint"

# The RFlyArm USD has a nested serial-chain hierarchy.  Use exact rigid-body
# paths for the FrameTransformer (rather than a broad ``.*`` expression, which
# would also match the visual child prims with the same display name).
ARM_BASE_PRIM_PATH = "{ENV_REGEX_NS}/Robot/Geometry/world/flight_base"
ARM_LINK6_PRIM_PATH = (
    "{ENV_REGEX_NS}/Robot/Geometry/world/flight_base/"
    "arm_link1/arm_link2/arm_link3/arm_link4/arm_link5/arm_link6"
)
RIGHT_FINGER_PRIM_PATH = ARM_LINK6_PRIM_PATH + "/gripper_r1/gripper_r2"
LEFT_FINGER_PRIM_PATH = ARM_LINK6_PRIM_PATH + "/gripper_l1/gripper_l2"
SOCKET_PRIM_PATH = "{ENV_REGEX_NS}/TargetBulb/Socket"
BULB_PRIM_PATH = "{ENV_REGEX_NS}/TargetBulb/Bulb"

# Names follow the Open Drawer convention: one frame sensor for the tool and
# one for the manipulated object.  Keeping the sensors separate also makes it
# impossible to accidentally subtract a body pose from a frame pose.
EE_FRAME_SENSOR = "ee_frame"
BULB_FRAME_SENSOR = "bulb_frame"

PLATFORM_POSITION = (0.06, -0.20, 0.345)
# Per-reset platform translation randomization.  The robot root is the
# RFlyArm platform root, so this moves the complete arm/platform together
# while preserving its nominal height and orientation.
PLATFORM_XY_RANDOMIZATION_M = 0.005
BULB_POSITION = (0.0, 0.0, 0.907665)
BULB_ORIENTATION_XYZW = (0.0, -math.sqrt(0.5), 0.0, math.sqrt(0.5))
CEILING_POSITION = (0.0, 0.0, 0.970165)
CEILING_SIZE = (1.5, 1.5, 0.04)

# TCP is defined in the link_6 local frame: p_TCP_world =
# p_link6_world + R_link6_world @ (0, 0, 0.16).
TCP_OFFSET = (0.0, 0.0, 0.16)
# Centers of the distal inner edges of the gripper_l2/r2 meshes, expressed in
# each rigid body's local frame.  These are physical mesh endpoints, not the
# centers of the long finger pads; the TCP remains an independent frame.
RIGHT_FINGERTIP_OFFSET = (-0.01406497, 0.10736100, -0.00770000)
LEFT_FINGERTIP_OFFSET = (0.01406497, 0.10736100, -0.00770000)
BULB_GRASP_OFFSET = (0.0, 0.0, -0.059375)

# Open Drawer-style fingertip shaping constants.  The approach term compares
# world-x coordinates, while every enclosure gate projects the endpoints onto
# TCP local x and requires the validated left-negative/right-positive ordering.
FINGER_APPROACH_OFFSET = 0.005
# Distance scale for the continuous TCP approach reward.  The hard envelope
# and effective-grasp distance threshold remains GRASP_DISTANCE_THRESHOLD.
TCP_APPROACH_REWARD_SCALE = 0.12

GRIPPER_OPEN_POS = 0.5
GRIPPER_CLOSE_POS = -0.5
# Effective grasp additionally requires the driven master joint to be closed.
GRIPPER_EFFECTIVE_CLOSED_THRESHOLD = -0.4
# Measured by ``scripts/tcp_offset_probe.py`` at the validated remove_bulb.py
# grasp pose: the gripper seizes the bulb at a 43 mm radius from the bulb axis,
# while ``grasp_ring`` sits exactly on that axis (radial offset 0.00 mm).  Since
# ``ee_tcp`` and the fingertip midpoint are nearly coincident (7.5-17 mm apart),
# ``||ee_tcp - grasp_ring||`` can never fall below ~42 mm for a correct grasp.
# The measured values are 42.2 mm closed but 50.7-53.0 mm open, so a 50 mm gate
# is unreachable while the gripper is still open -- yet the envelope, unlike
# effective grasp, deliberately does not require closure.  60 mm leaves ~7 mm of
# slack open and ~18 mm closed, restoring the envelope as a pre-grasp criterion.
GRASP_DISTANCE_THRESHOLD = 0.06
# The grasp envelope uses the raw TCP/bulb axis dot product and a 60 mm TCP window.
ALIGN_EE_BULB_THRESHOLD = 0.8
FINGERTIP_WORLD_X_DISTANCE_THRESHOLD = 0.005
# The closure reward uses this same physical open command as the reference in
# Open Drawer's ``sum(open_joint_pos - q)`` formula.
# The screw joint's physical range is [-180°, 0°], so positive removal
# progress is represented directly by ``-q``.
TARGET_ROTATION_DEG = 30.0
TARGET_ROTATION_RAD = math.radians(TARGET_ROTATION_DEG)


@configclass
class BulbRemovalSceneCfg(InteractiveSceneCfg):
    """Minimal vectorized scene for visual inspection and RL training."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(100.0, 100.0),
            physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
                static_friction=0.8,
                dynamic_friction=0.7,
                restitution=0.0,
            ),
        ),
    )

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            func=mdp.spawn_rflyarm,
            usd_path=str(RFLYARM_USD),
            articulation_props=sim_utils.PhysxArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=False,
                solver_position_iteration_count=128,
                solver_velocity_iteration_count=32,
            ),
        ),
        articulation_root_prim_path="/Geometry/world",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=PLATFORM_POSITION,
            rot=(0.0, 0.0, 0.0, 1.0),
            joint_pos={
                r"^(?!gripper_joint_(?:r1|r2|r3|l1|l2|l3)$).*$": 0.0,
                **{
                    name: sign * GRIPPER_OPEN_POS
                    for name, sign in zip(
                        GRIPPER_JOINT_NAMES,
                        GRIPPER_POSITION_SIGNS,
                        strict=True,
                    )
                },
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "flight_joint_locks": ImplicitActuatorCfg(
                joint_names_expr=[
                    "^(?!gripper_joint_)(?!arm_joint[1-6]$)"
                    "(?!joint_wrist[12]$)(?!joint_fore[123]$).*$"
                ],
                effort_limit_sim=10_000.0,
                velocity_limit_sim=5.0,
                stiffness=10_000.0,
                damping=1_000.0,
            ),
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["^arm_joint[123]$", "^arm_joint[56]$"],
                effort_limit_sim=500.0,
                velocity_limit_sim=5.0,
                stiffness=4_000.0,
                damping=100.0,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=[f"^{GRIPPER_JOINT_NAME}$"],
                effort_limit_sim=10_000_000.0,
                velocity_limit_sim=5.0,
                stiffness=200.0,
                damping=5.0,
            ),
        },
    )

    bulb = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/TargetBulb",
        spawn=sim_utils.UsdFileCfg(
            func=mdp.spawn_ceiling_bulb,
            usd_path=str(TARGET_BULB_USD),
            scale=(0.5, 0.5, 0.5),
            articulation_props=sim_utils.PhysxArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=False,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=BULB_POSITION,
            rot=BULB_ORIENTATION_XYZW,
            joint_pos={SCREW_JOINT_NAME: 0.0},
            joint_vel={SCREW_JOINT_NAME: 0.0},
        ),
        actuators={},
    )

    # The TCP, fingertip and bulb poses below are generated from PhysX
    # articulation results by FrameTransformer; no observation or reward code
    # performs a second hand-written FK calculation.  Built-in debug drawing is
    # disabled because it renders every source/target frame plus connecting
    # lines.  ``visualization.py`` selects only the four requested task axes.
    ee_frame = FrameTransformerCfg(
        prim_path=ARM_BASE_PRIM_PATH,
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=ARM_LINK6_PRIM_PATH,
                name="ee_tcp",
                offset=OffsetCfg(pos=TCP_OFFSET),
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path=LEFT_FINGER_PRIM_PATH,
                name="left_fingertip",
                offset=OffsetCfg(pos=LEFT_FINGERTIP_OFFSET),
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path=RIGHT_FINGER_PRIM_PATH,
                name="right_fingertip",
                offset=OffsetCfg(pos=RIGHT_FINGERTIP_OFFSET),
            ),
        ],
    )
    bulb_frame = FrameTransformerCfg(
        prim_path=SOCKET_PRIM_PATH,
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=BULB_PRIM_PATH,
                name="bulb",
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path=BULB_PRIM_PATH,
                name="grasp_ring",
                offset=OffsetCfg(pos=BULB_GRASP_OFFSET),
            ),
        ],
    )

    ceiling = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ceiling",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=CEILING_POSITION,
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
        spawn=sim_utils.CuboidCfg(
            size=CEILING_SIZE,
            rigid_props=sim_utils.PhysxRigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.PhysxCollisionPropertiesCfg(
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
                static_friction=0.7,
                dynamic_friction=0.6,
                restitution=0.0,
            ),
            visual_material=sim_utils.GlassMdlCfg(
                glass_color=(1.0, 1.0, 1.0),
                frosting_roughness=0.0,
                thin_walled=True,
                glass_ior=1.0,
            ),
        ),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.85, 0.85, 0.85), intensity=900.0),
    )

    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(color=(1.0, 0.96, 0.90), intensity=1200.0, angle=0.7),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.20, -0.35, 0.05, 0.91)),
    )


@configclass
class ActionsCfg:
    """Five q-default-relative arm targets plus a binary gripper command."""

    arm = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ACTIVE_JOINT_NAMES,
        preserve_order=True,
        scale=1.0,
        use_default_offset=True,
    )
    gripper = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[GRIPPER_JOINT_NAME],
        open_command_expr={GRIPPER_JOINT_NAME: +GRIPPER_OPEN_POS},
        close_command_expr={GRIPPER_JOINT_NAME: GRIPPER_CLOSE_POS},
    )


@configclass
class ObservationsCfg:
    """Compact proprioception and signed bulb-task state for the policy."""

    @configclass
    class PolicyCfg(ObsGroup):
        controlled_joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=ACTION_CONTROLLED_JOINT_NAMES,
                    preserve_order=True,
                )
            },
        )
        controlled_joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=ACTION_CONTROLLED_JOINT_NAMES,
                    preserve_order=True,
                )
            },
        )
        bulb_joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "bulb", joint_names=[SCREW_JOINT_NAME], preserve_order=True
                )
            },
        )
        bulb_joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "bulb", joint_names=[SCREW_JOINT_NAME], preserve_order=True
                )
            },
        )
        tcp_to_bulb = ObsTerm(func=mdp.tcp_to_bulb)
        last_action = ObsTerm(
            func=mdp.last_action,
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Scene reset plus bounded platform x/y initialization randomization."""

    # Keep the Open Drawer default: action terms, rather than reset events,
    # own the joint targets (reset_joint_targets=False).
    reset_scene = EventTerm(
        func=mdp.reset_scene_to_default,
        mode="reset",
    )
    randomize_platform_xy = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-PLATFORM_XY_RANDOMIZATION_M, PLATFORM_XY_RANDOMIZATION_M),
                "y": (-PLATFORM_XY_RANDOMIZATION_M, PLATFORM_XY_RANDOMIZATION_M),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


@configclass
class RewardsCfg:
    """Open Drawer-style staged rewards for the 30-degree rotation task."""

    approach_ee_bulb = RewTerm(
        func=mdp.approach_ee_bulb,
        weight=2.0,
        params={"scale": TCP_APPROACH_REWARD_SCALE},
    )
    align_ee_bulb = RewTerm(
        func=mdp.align_ee_bulb,
        weight=0.5,
    )
    approach_gripper_bulb = RewTerm(
        func=mdp.approach_gripper_bulb,
        weight=5.0,
        params={"offset": FINGER_APPROACH_OFFSET},
    )
    align_grasp_around_bulb = RewTerm(
        func=mdp.align_grasp_around_bulb,
        weight=0.125,
    )
    grasp_bulb = RewTerm(
        func=mdp.grasp_bulb,
        weight=0.5,
        params={
            "threshold": GRASP_DISTANCE_THRESHOLD,
            "align_ee_threshold": ALIGN_EE_BULB_THRESHOLD,
            "fingertip_world_x_threshold": FINGERTIP_WORLD_X_DISTANCE_THRESHOLD,
            "open_joint_pos": GRIPPER_OPEN_POS,
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[GRIPPER_JOINT_NAME], preserve_order=True
            ),
        },
    )
    rotate_progress = RewTerm(
        func=mdp.bulb_rotation_bonus,
        weight=7.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "bulb", joint_names=[SCREW_JOINT_NAME], preserve_order=True
            ),
            "gripper_asset_cfg": SceneEntityCfg(
                "robot", joint_names=[GRIPPER_JOINT_NAME], preserve_order=True
            ),
            "effective_grasp_threshold": GRASP_DISTANCE_THRESHOLD,
            "align_ee_threshold": ALIGN_EE_BULB_THRESHOLD,
            "fingertip_world_x_threshold": FINGERTIP_WORLD_X_DISTANCE_THRESHOLD,
            "gripper_closed_threshold": GRIPPER_EFFECTIVE_CLOSED_THRESHOLD,
            "success_threshold": TARGET_ROTATION_RAD,
        },
    )
    multi_stage_rotate = RewTerm(
        func=mdp.multi_stage_rotate,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "bulb", joint_names=[SCREW_JOINT_NAME], preserve_order=True
            ),
            "gripper_asset_cfg": SceneEntityCfg(
                "robot", joint_names=[GRIPPER_JOINT_NAME], preserve_order=True
            ),
            "target_angle_rad": TARGET_ROTATION_RAD,
            "effective_grasp_threshold": GRASP_DISTANCE_THRESHOLD,
            "align_ee_threshold": ALIGN_EE_BULB_THRESHOLD,
            "fingertip_world_x_threshold": FINGERTIP_WORLD_X_DISTANCE_THRESHOLD,
            "gripper_closed_threshold": GRIPPER_EFFECTIVE_CLOSED_THRESHOLD,
        },
    )
    # Both kernels are sums of squares, so they are non-negative; penalties are
    # expressed by a negative weight (Open Drawer uses -1e-2 / -1e-4).  Sized
    # against scripts/noise_penalty_probe.py, which measured action_rate_l2
    # = 9.4546 and joint_vel_l2 = 59.6523 at the policy's own sigma of 0.8875.
    # action_rate scales strictly as sigma^2 (1.9267 at sigma=0.4, predicted
    # 1.92), so -0.015 costs 2.6% of the reward now and self-anneals to 0.1% by
    # sigma=0.2.  joint_vel_l2 does not (42.73 at sigma=0.4, only 28% lower):
    # contact and PD saturation dominate, so the policy cannot pay it down by
    # reducing noise, only by moving slower -- which fights rotate_progress.
    # Hence the deliberately weak -0.0005 on that term.
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.0001)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0001,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=ACTION_CONTROLLED_JOINT_NAMES, preserve_order=True
            )
        },
    )


@configclass
class TerminationsCfg:
    """Open Drawer-compatible time-limit termination."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class BulbRemovalRlEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration of the Open Drawer-style 30-degree removal task."""

    scene: BulbRemovalSceneCfg = BulbRemovalSceneCfg(
        # Tested on the local RTX 5080: 4096 low-dimensional environments
        # run without OOM and maximize simulation throughput in headless mode.
        num_envs=4096,
        env_spacing=2.0,
        replicate_physics=True,
    )
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        # Match the cabinet benchmark's one-action-per-physics-step cadence.
        # RewardManager uses ``step_dt = sim.dt * decimation`` for all
        # per-second terms.
        self.decimation = 1
        # Match Open Drawer: 8 seconds at 60 Hz gives 480 control steps.
        self.episode_length_s = 8.0

        self.viewer.eye = (1.8, -1.8, 1.4)
        self.viewer.lookat = (0.0, 0.0, 0.58)

        self.sim.dt = 1.0 / 60.0
        self.sim.render_interval = self.decimation
        self.sim.render.enable_translucency = True
        self.sim.render.rendering_mode = "quality"
        # The imported RFlyArm links contain same-named visual children.  The
        # recursive PhysX tensor matcher otherwise probes those non-rigid
        # children for every environment and emits thousands of warnings.
        render_settings = dict(self.sim.render.carb_settings or {})
        render_settings["/physics/tensors/recursiveLeafPatternMatch"] = False
        self.sim.render.carb_settings = render_settings
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            friction_correlation_distance=0.00625,
        )
