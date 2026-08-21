# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Free-flight bulb removal with an internal flight controller and PPO manipulation."""

from __future__ import annotations

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import (
    action_rate_l2 as isaac_action_rate_l2,
    joint_vel_l2 as isaac_joint_vel_l2,
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg, OffsetCfg
from isaaclab.utils.configclass import configclass
from isaaclab_physx.physics import PhysxCfg

from . import mdp
from .mdp.spec import ACTIVE_JOINT_NAMES, GRIPPER_JOINT_NAMES, GRIPPER_POSITION_SIGNS


PARENT_REPO_ROOT = Path(__file__).resolve().parents[7]
RFLYARM_USD = PARENT_REPO_ROOT / "Collected_World/SubUSDs/rflyarm_flu.usda"
TARGET_BULB_USD = PARENT_REPO_ROOT / "Collected_World/SubUSDs/target_bulb.usd"
for _asset_path in (RFLYARM_USD, TARGET_BULB_USD):
    if not _asset_path.is_file():
        raise FileNotFoundError(f"Required parent-repository asset is missing: {_asset_path}")

ACTIVE_JOINT_NAMES = list(ACTIVE_JOINT_NAMES)
GRIPPER_JOINT_NAME = "gripper_joint_r1"
ACTION_CONTROLLED_JOINT_NAMES = [*ACTIVE_JOINT_NAMES, GRIPPER_JOINT_NAME]
SCREW_JOINT_NAME = "ceiling_screw_joint"

ARM_BASE_PRIM_PATH = "{ENV_REGEX_NS}/Robot/Geometry/world/flight_base"
ARM_LINK_PRIM_PATHS = tuple(
    ARM_BASE_PRIM_PATH + "/" + "/".join(f"arm_link{index}" for index in range(1, link_index + 1))
    for link_index in range(1, 7)
)
ARM_LINK6_PRIM_PATH = (
    "{ENV_REGEX_NS}/Robot/Geometry/world/flight_base/"
    "arm_link1/arm_link2/arm_link3/arm_link4/arm_link5/arm_link6"
)
RIGHT_FINGER_PRIM_PATH = ARM_LINK6_PRIM_PATH + "/gripper_r1/gripper_r2"
LEFT_FINGER_PRIM_PATH = ARM_LINK6_PRIM_PATH + "/gripper_l1/gripper_l2"
SOCKET_PRIM_PATH = "{ENV_REGEX_NS}/TargetBulb/Socket"
BULB_PRIM_PATH = "{ENV_REGEX_NS}/TargetBulb/Bulb"

# Keep the bulb at the fixed-platform task coordinates.  Only the free flight
# base starts and holds 0.05 m below that task's nominal platform.
REFERENCE_PLATFORM_POSITION = (0.06, -0.20, 0.295)
PLATFORM_POSITION = REFERENCE_PLATFORM_POSITION
HOVER_POSITION = PLATFORM_POSITION
HOVER_ORIENTATION_XYZW = (0.0, 0.0, 0.0, 1.0)
MAX_FLIGHT_LINEAR_SPEED_M_S = 5.0
MAX_FLIGHT_ANGULAR_SPEED_RAD_S = 4.0
TARGET_ASSEMBLY_TRANSLATION = tuple(
    current - reference
    for current, reference in zip(
        PLATFORM_POSITION, REFERENCE_PLATFORM_POSITION, strict=True
    )
)
BULB_POSITION = tuple(
    reference + shift
    for reference, shift in zip(
        (0.0, 0.0, 0.907665), TARGET_ASSEMBLY_TRANSLATION, strict=True
    )
)
BULB_ORIENTATION_XYZW = (0.0, -math.sqrt(0.5), 0.0, math.sqrt(0.5))

TCP_OFFSET = (0.0, 0.0, 0.16)
RIGHT_FINGERTIP_OFFSET = (-0.01406497, 0.10736100, -0.00770000)
LEFT_FINGERTIP_OFFSET = (0.01406497, 0.10736100, -0.00770000)
BULB_GRASP_OFFSET = (0.0, 0.0, -0.059375)
# Desired TCP orientation expressed in the grasp-ring frame (xyzw).  This was
# measured at the fixed task's validated grasp pose
# ``(0, 0.508030, 0.300483, 0.889699, 1.5700)`` and standardized to positive w.
DESIRED_TCP_QUAT_IN_GRASP = (-0.660149, 0.269925, -0.272623, 0.645771)

GRIPPER_OPEN_POS = 0.5
GRIPPER_CLOSE_POS = -0.5
GRIPPER_EFFECTIVE_CLOSED_THRESHOLD = -0.4
FINGER_APPROACH_OFFSET = 0.005
TCP_APPROACH_REWARD_SCALE = 0.12
GRASP_DISTANCE_THRESHOLD = 0.06
ALIGN_EE_BULB_THRESHOLD = 0.8
# Match ``bulb_removal_rl/README.md`` exactly: the two fingertip-to-grasp-ring
# distances used by the envelope are measured along world x.
FINGERTIP_WORLD_X_DISTANCE_THRESHOLD = 0.005

TARGET_ROTATION_DEG = 30.0
TARGET_ROTATION_RAD = math.radians(TARGET_ROTATION_DEG)


@configclass
class BulbRemovalHoverSceneCfg(InteractiveSceneCfg):
    """Free RFlyArm with the reference fixed-bulb assembly in manipulation range."""

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            func=mdp.spawn_rflyarm,
            usd_path=str(RFLYARM_USD),
            activate_contact_sensors=True,
            articulation_props=sim_utils.PhysxArticulationRootPropertiesCfg(
                fix_root_link=False,
                enabled_self_collisions=False,
                solver_position_iteration_count=128,
                solver_velocity_iteration_count=32,
            ),
        ),
        # With ``fix_root_link=False`` PhysX promotes the first dynamic body,
        # ``flight_base``, to the reduced-coordinate articulation root.  The
        # fixed-platform task could address the parent Xform, but a free-flight
        # articulation must bind the tensor view to the actual root body.
        articulation_root_prim_path="/Geometry/world/flight_base",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=PLATFORM_POSITION,
            rot=HOVER_ORIENTATION_XYZW,
            joint_pos={
                r"^(?!gripper_joint_(?:r1|r2|r3|l1|l2|l3)$).*$": 0.0,
                **{
                    name: sign * GRIPPER_OPEN_POS
                    for name, sign in zip(GRIPPER_JOINT_NAMES, GRIPPER_POSITION_SIGNS, strict=True)
                },
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            # These lock only RFlyArm's passive internal frame joints.  They do
            # not connect flight_base to the world.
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
                velocity_limit_sim=1.0,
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
            FrameTransformerCfg.FrameCfg(prim_path=BULB_PRIM_PATH, name="bulb"),
            FrameTransformerCfg.FrameCfg(
                prim_path=BULB_PRIM_PATH,
                name="grasp_ring",
                offset=OffsetCfg(pos=BULB_GRASP_OFFSET),
            ),
        ],
    )

    # RFlyArm's rigid bodies form a nested USD hierarchy.  PhysX contact views
    # require each selected body to be a direct child of the configured parent,
    # so use one lightweight sensor per safety-critical body instead of the
    # usual flat ``Robot/.*`` pattern.
    flight_base_contact = ContactSensorCfg(
        prim_path=ARM_BASE_PRIM_PATH,
        update_period=0.0,
        history_length=3,
        track_air_time=False,
        debug_vis=False,
    )
    arm_link1_contact = ContactSensorCfg(
        prim_path=ARM_LINK_PRIM_PATHS[0], update_period=0.0, history_length=3, track_air_time=False
    )
    arm_link2_contact = ContactSensorCfg(
        prim_path=ARM_LINK_PRIM_PATHS[1], update_period=0.0, history_length=3, track_air_time=False
    )
    arm_link3_contact = ContactSensorCfg(
        prim_path=ARM_LINK_PRIM_PATHS[2], update_period=0.0, history_length=3, track_air_time=False
    )
    arm_link4_contact = ContactSensorCfg(
        prim_path=ARM_LINK_PRIM_PATHS[3], update_period=0.0, history_length=3, track_air_time=False
    )
    arm_link5_contact = ContactSensorCfg(
        prim_path=ARM_LINK_PRIM_PATHS[4], update_period=0.0, history_length=3, track_air_time=False
    )
    arm_link6_contact = ContactSensorCfg(
        prim_path=ARM_LINK_PRIM_PATHS[5], update_period=0.0, history_length=3, track_air_time=False
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.85, 0.85, 0.85), intensity=900.0),
    )

    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(
            color=(1.0, 0.96, 0.90), intensity=1200.0, angle=0.7
        ),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.20, -0.35, 0.05, 0.91)),
    )


@configclass
class ActionsCfg:
    """Manipulation-stage body wrench, arm targets, and gripper command."""

    body_wrench = mdp.AbsoluteBodyWrenchActionCfg(asset_name="robot")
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
class HoverActionsCfg:
    """Policy-independent flight plus README-compatible manipulation actions.

    The zero-dimensional flight term runs at every physics substep and does
    not consume policy actions.  PPO only outputs the five arm offsets and one
    binary gripper command.
    """

    flight_controller = mdp.FlightControllerActionCfg(
        asset_name="robot",
        target_position=HOVER_POSITION,
        target_yaw=0.0,
    )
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
    """Forty-five manipulation-stage policy observations."""

    @configclass
    class PolicyCfg(ObsGroup):
        flight_base_state = ObsTerm(
            func=mdp.flight_base_state,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=["flight_base"], preserve_order=True
                ),
                "reference_pos": HOVER_POSITION,
                "reference_quat": HOVER_ORIENTATION_XYZW,
            },
        )
        rotor_thrusts = ObsTerm(
            func=mdp.rotor_thrusts,
            params={"action_name": "body_wrench", "normalize": True},
        )
        controlled_joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=ACTION_CONTROLLED_JOINT_NAMES,
                    preserve_order=True,
                ),
                "relative_to_default": True,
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
        tcp_to_bulb = ObsTerm(func=mdp.tcp_to_bulb_local)
        last_action = ObsTerm(func=mdp.last_executed_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class HoverObservationsCfg:
    """Thirty-eight flight and manipulation observations for the policy."""

    @configclass
    class PolicyCfg(ObsGroup):
        flight_base_state = ObsTerm(
            func=mdp.flight_base_state_body,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=["flight_base"], preserve_order=True
                ),
                "reference_pos": HOVER_POSITION,
                "reference_quat": HOVER_ORIENTATION_XYZW,
            },
        )
        controlled_joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=ACTION_CONTROLLED_JOINT_NAMES,
                    preserve_order=True,
                ),
                "relative_to_default": False,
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
        tcp_to_bulb = ObsTerm(func=mdp.tcp_to_bulb_local)
        tcp_grasp_attitude_error = ObsTerm(
            func=mdp.tcp_grasp_attitude_error,
            params={"desired_tcp_quat_in_grasp": DESIRED_TCP_QUAT_IN_GRASP},
        )
        last_action = ObsTerm(func=mdp.last_executed_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset every environment to the exact configured initial state."""

    reset_scene = EventTerm(
        func=mdp.reset_scene_to_default,
        mode="reset",
        params={"reset_joint_targets": True},
    )


@configclass
class HoverRewardsCfg:
    """Hover costs, velocity damping, and the safety-failure penalty."""

    position = RewTerm(
        func=mdp.hover_position_error_bounded_l2,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "hover_position": HOVER_POSITION,
            "saturation_distance_m": 1.0,
        },
    )
    attitude = RewTerm(
        func=mdp.hover_attitude_error_l2,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "hover_orientation": HOVER_ORIENTATION_XYZW,
        },
    )
    linear_velocity = RewTerm(
        func=mdp.hover_linear_velocity_l2,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    angular_velocity = RewTerm(
        func=mdp.hover_angular_velocity_l2,
        weight=-0.20,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    failure_termination = RewTerm(
        func=mdp.selected_termination_any,
        # RewardManager multiplies by step_dt=0.02 s, yielding one -200
        # penalty whether one or more failure gates fire on the same step.
        weight=-10000.0,
        params={
            "term_names": ("linear_speed_out", "angular_speed_out"),
        },
    )


@configclass
class GraspRewardsCfg(HoverRewardsCfg):
    """Moving-platform reach and grasp shaping."""

    approach_ee_bulb = RewTerm(
        func=mdp.approach_ee_bulb,
        weight=2.0,
        params={"scale": TCP_APPROACH_REWARD_SCALE},
    )
    align_ee_bulb = RewTerm(func=mdp.align_ee_bulb, weight=0.5)
    approach_gripper_bulb = RewTerm(
        func=mdp.approach_gripper_bulb,
        weight=5.0,
        params={"offset": FINGER_APPROACH_OFFSET},
    )
    align_grasp_around_bulb = RewTerm(func=mdp.align_grasp_around_bulb, weight=0.125)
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


@configclass
class RewardsCfg(HoverRewardsCfg):
    """Five hover rewards plus the fixed-platform manipulation rewards."""
    approach_ee_bulb = RewTerm(
        func=mdp.approach_ee_bulb,
        weight=2.0,
        params={"scale": TCP_APPROACH_REWARD_SCALE},
    )
    align_ee_bulb = RewTerm(func=mdp.align_ee_bulb, weight=0.5)
    approach_gripper_bulb = RewTerm(
        func=mdp.approach_gripper_bulb,
        weight=5.0,
        params={"offset": FINGER_APPROACH_OFFSET},
    )
    align_grasp_around_bulb = RewTerm(func=mdp.align_grasp_around_bulb, weight=0.125)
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
        func=mdp.BulbRotationBonus,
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
    action_rate = RewTerm(
        func=isaac_action_rate_l2,
        weight=-0.0001,
    )
    joint_vel = RewTerm(
        func=isaac_joint_vel_l2,
        weight=-0.0001,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=ACTION_CONTROLLED_JOINT_NAMES,
                preserve_order=True,
            )
        },
    )


@configclass
class HoverTerminationsCfg:
    """End on timeout or when flight-base linear speed exceeds 5 m/s."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    linear_speed_out = DoneTerm(
        func=mdp.flight_linear_speed_out,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "max_speed_m_s": MAX_FLIGHT_LINEAR_SPEED_M_S,
        },
    )


@configclass
class TerminationsCfg(HoverTerminationsCfg):
    """End only on timeout or flight-base linear/angular speed limits."""

    angular_speed_out = DoneTerm(
        func=mdp.flight_angular_speed_out,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "max_speed_rad_s": MAX_FLIGHT_ANGULAR_SPEED_RAD_S,
        },
    )


@configclass
class BulbRemovalHoverRlEnvCfg(ManagerBasedRLEnvCfg):
    """Independent flight control with PPO arm/gripper bulb removal."""

    scene: BulbRemovalHoverSceneCfg = BulbRemovalHoverSceneCfg(
        num_envs=1024,
        env_spacing=2.0,
        replicate_physics=True,
    )
    observations: HoverObservationsCfg = HoverObservationsCfg()
    actions: HoverActionsCfg = HoverActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        # Run the multibody/contact dynamics at 100 Hz while exposing
        # actions, observations, rewards, and terminations to the policy at
        # 50 Hz.  Each policy command is therefore held for two physics steps.
        self.decimation = 2
        self.episode_length_s = 8.0

        self.viewer.eye = (1.8, -1.8, 1.4)
        self.viewer.lookat = (0.0, 0.0, 0.58)

        self.sim.dt = 1.0 / 100.0
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            friction_correlation_distance=0.00625,
            enable_external_forces_every_iteration=True,
            solve_articulation_contact_last=True,
        )
        render_settings = dict(self.sim.render.carb_settings or {})
        render_settings["/physics/tensors/recursiveLeafPatternMatch"] = False
        self.sim.render.carb_settings = render_settings


@configclass
class RFlyArmAbsoluteHoverEnvCfg(BulbRemovalHoverRlEnvCfg):
    """Backward-compatible alias for the joint-augmented hover configuration."""

    rewards: HoverRewardsCfg = HoverRewardsCfg()
    terminations: HoverTerminationsCfg = HoverTerminationsCfg()


@configclass
class BulbGraspHoverRlEnvCfg(BulbRemovalHoverRlEnvCfg):
    """Second curriculum stage: reach and grasp while maintaining absolute hover."""

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: GraspRewardsCfg = GraspRewardsCfg()
    terminations: HoverTerminationsCfg = HoverTerminationsCfg()


@configclass
class BulbRemovalHoverRlPlayEnvCfg(BulbRemovalHoverRlEnvCfg):
    """Single-environment deterministic configuration for playback and probes."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 1


__all__ = [
    "BulbGraspHoverRlEnvCfg",
    "BulbRemovalHoverRlEnvCfg",
    "BulbRemovalHoverRlPlayEnvCfg",
    "RFlyArmAbsoluteHoverEnvCfg",
]
