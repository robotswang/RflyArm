"""Isaac Lab scene assembly and main simulation loop for Rflyarm."""

from __future__ import annotations

import json
import math
import os

import torch

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from simulation.robot.multirotor_dynamics import MultirotorDynamics
from simulation.world.ceiling_bulb import (
    CeilingBulbMechanism,
    define_ceiling_bulb_joint,
)
from simulation.robot.arm_controller import FlightArmController
from simulation.robot.flight_controller import FlightController
from simulation.robot.gripper_controller import FlightGripperController
from simulation.ros.bridge import RflyarmRos2Bridge
from simulation.visualization.rotors import RotorVisualizer
from simulation.config import (
    DEVICE,
    PHYSICS_DT,
    RENDER_INTERVAL,
    VIEW_EYE,
    VIEW_TARGET,
)
from simulation.world.scene_config import ROTOR_VISUALS_ROOT, RflyarmSceneCfg
from simulation.world.stage_setup import compose_scene_layout
from simulation.world.camera_mount import update_depth_camera_pose
from simulation.visualization.markers import (
    add_arm_ee_marker,
    add_depth_camera_body_marker,
    add_ceiling_angle_markers,
    add_ceiling_bulb_grasp_ring,
    sample_ceiling_visualization_state,
    update_arm_ee_marker,
    update_ceiling_angle_markers,
    update_ceiling_bulb_grasp_ring,
)


INITIAL_AIRBORNE_POSE_ENV = "RFLYARM_INITIAL_AIRBORNE_POSE"
DEFAULT_AIRBORNE_POSE = (0.06, -0.2, 7.701665, 0.0, 0.0, 0.0, 1.0)
HOVER_POSITION_GAINS = (1.0, 1.0, 4.0)
HOVER_VELOCITY_GAINS = (4.5, 4.5, 12.0)
HOVER_MAX_UPWARD_ACCELERATION_M_S2 = 7.0
HOVER_MAX_DOWNWARD_ACCELERATION_M_S2 = 5.0
HOVER_MAX_YAW_TORQUE_N_M = 1.0


def _initial_airborne_pose_from_environment(environment=None) -> tuple[float, ...] | None:
    """Decode an optional pose at which the vehicle starts already airborne."""

    environment = os.environ if environment is None else environment
    raw = environment.get(INITIAL_AIRBORNE_POSE_ENV)
    if raw is None or not str(raw).strip():
        return None
    try:
        payload = json.loads(str(raw))
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"{INITIAL_AIRBORNE_POSE_ENV} must be a JSON pose object"
        ) from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"{INITIAL_AIRBORNE_POSE_ENV} must be a JSON object")

    position_payload = payload.get("position")
    orientation_payload = payload.get("orientation")
    if not isinstance(position_payload, dict) or not isinstance(orientation_payload, dict):
        raise RuntimeError(
            f"{INITIAL_AIRBORNE_POSE_ENV} requires position and orientation objects"
        )
    try:
        position = tuple(float(position_payload[name]) for name in ("x", "y", "z"))
        quaternion = tuple(
            float(orientation_payload[name]) for name in ("x", "y", "z", "w")
        )
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise RuntimeError(
            f"{INITIAL_AIRBORNE_POSE_ENV} position/orientation values must be numeric"
        ) from error
    if not all(math.isfinite(value) for value in (*position, *quaternion)):
        raise RuntimeError(f"{INITIAL_AIRBORNE_POSE_ENV} values must be finite")

    quaternion_norm = math.sqrt(sum(value * value for value in quaternion))
    if not math.isfinite(quaternion_norm) or quaternion_norm < 1.0e-8:
        raise RuntimeError(
            f"{INITIAL_AIRBORNE_POSE_ENV} orientation must be a non-zero quaternion"
        )
    normalized_quaternion = tuple(value / quaternion_norm for value in quaternion)
    return (*position, *normalized_quaternion)


def _yaw_from_xyzw(quaternion: tuple[float, ...]) -> float:
    """Return the yaw represented by a normalized ``xyzw`` quaternion."""

    x, y, z, w = quaternion
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def run_simulator(
    simulation_app,
    sim: SimulationContext,
    scene: InteractiveScene,
    ceiling_bulb: CeilingBulbMechanism,
    initial_airborne_pose: tuple[float, ...] | None = None,
) -> None:
    """Run the flight scene until the Isaac Sim window is closed."""

    robot = scene["rflyarm"]
    arm_ee_marker = add_arm_ee_marker(sim.stage)
    ceiling_angle_markers = add_ceiling_angle_markers(sim.stage)
    ceiling_bulb_grasp_ring = add_ceiling_bulb_grasp_ring(sim.stage)
    ceiling_visual_state = sample_ceiling_visualization_state(scene)
    update_ceiling_bulb_grasp_ring(
        ceiling_visual_state,
        ceiling_bulb_grasp_ring,
    )
    update_ceiling_angle_markers(
        ceiling_visual_state,
        ceiling_angle_markers,
        show_current=ceiling_bulb.angle_marker_visible,
    )
    sim_dt = sim.get_physics_dt()
    if initial_airborne_pose is None:
        initial_airborne_pose = DEFAULT_AIRBORNE_POSE
    startup_flight_target = (
        *initial_airborne_pose[:3],
        _yaw_from_xyzw(initial_airborne_pose[3:]),
    )

    flight = FlightController(
        robot=robot,
        dt=sim_dt,
        target=startup_flight_target,
        platform_lock=None,
    )
    # Keep the firmer hover tuning local to this runtime.
    flight.k_pos.copy_(flight.k_pos.new_tensor(HOVER_POSITION_GAINS))
    flight.k_vel.copy_(flight.k_vel.new_tensor(HOVER_VELOCITY_GAINS))
    flight.max_upward_acceleration = HOVER_MAX_UPWARD_ACCELERATION_M_S2
    flight.max_downward_acceleration = HOVER_MAX_DOWNWARD_ACCELERATION_M_S2
    flight.max_yaw_torque = HOVER_MAX_YAW_TORQUE_N_M
    dynamics = MultirotorDynamics(robot=robot, dt=sim_dt)
    takeoff_target = startup_flight_target
    takeoff_active = True
    # The root pose and zero velocity were written before this loop. Start the
    # motor model at hover thrust and engage position feedback immediately;
    # this runtime never creates a platform FixedJoint or waits for takeoff.
    flight.set_target(takeoff_target[:3], yaw=takeoff_target[3])
    print(
        "[Rflyarm] airborne initialization active: "
        f"target={takeoff_target[:3]} yaw={takeoff_target[3]:.3f}; "
        "no platform FixedJoint; hover controller engaged"
    )

    flight_arm = FlightArmController(robot=robot)
    gripper = FlightGripperController(robot=robot)
    rotor_visualizer = RotorVisualizer(
        stage=sim.stage,
        rotor_visuals_root=ROTOR_VISUALS_ROOT,
        device=robot.device,
    )
    rotor_visualizer.sync_to_usd()
    all_joint_ids = torch.arange(
        robot.num_joints, device=robot.device, dtype=torch.int32
    )
    locked_joint_mask = torch.ones(
        robot.num_joints, device=robot.device, dtype=torch.bool
    )
    locked_joint_mask[flight_arm.joint_ids.to(dtype=torch.long)] = False
    # The arm's passive joints are resolved by their USD fixed-tendon and mimic
    # constraints.  Holding them at zero every step would fight those solvers.
    locked_joint_mask[flight_arm.follower_joint_ids.to(dtype=torch.long)] = False
    locked_joint_mask[gripper.joint_ids.to(dtype=torch.long)] = False
    locked_joint_ids = all_joint_ids[locked_joint_mask]
    joint_hold_target = torch.zeros(
        (robot.num_instances, locked_joint_ids.numel()),
        device=robot.device,
        dtype=torch.float32,
    )

    hand_camera = scene["hand_camera"]
    head_camera = scene["head_camera"]
    hand_camera_offset_position = torch.tensor(
        hand_camera.cfg.offset.pos,
        device=robot.device,
        dtype=torch.float32,
    ).reshape(1, 3)
    hand_camera_offset_quaternion = torch.tensor(
        hand_camera.cfg.offset.rot,
        device=robot.device,
        dtype=torch.float32,
    ).reshape(1, 4)
    head_camera_offset_position = torch.tensor(
        head_camera.cfg.offset.pos,
        device=robot.device,
        dtype=torch.float32,
    ).reshape(1, 3)
    head_camera_offset_quaternion = torch.tensor(
        head_camera.cfg.offset.rot,
        device=robot.device,
        dtype=torch.float32,
    ).reshape(1, 4)
    update_depth_camera_pose(
        robot,
        hand_camera,
        flight_arm.end_effector_body_id,
        hand_camera_offset_position,
        hand_camera_offset_quaternion,
    )
    update_depth_camera_pose(
        robot,
        head_camera,
        flight.body_id,
        head_camera_offset_position,
        head_camera_offset_quaternion,
    )
    add_depth_camera_body_marker(sim.stage, "/World/hand_camera")
    add_depth_camera_body_marker(sim.stage, "/World/head_camera")

    print(f"[Rflyarm] bodies ({robot.num_bodies}): {robot.body_names}")
    print(f"[Rflyarm] joints ({robot.num_joints}): {robot.joint_names}")
    print(f"[Rflyarm] total mass: {flight.mass_kg:.6f} kg")
    print(
        f"[Rflyarm] timing: physics_dt={sim_dt:.9f}s "
        f"physics_hz={1.0 / sim_dt:.3f} render_interval={RENDER_INTERVAL}"
    )
    initial_position, initial_quaternion, _initial_linear, _initial_angular = (
        flight.state()
    )
    print(f"[Rflyarm] initial flight-body position: {initial_position[0].tolist()}")
    print(
        "[Rflyarm] initial flight-body quaternion xyzw: "
        f"{initial_quaternion[0].tolist()}"
    )
    print(
        "[Rflyarm] takeoff: vehicle initialized airborne at the configured pose; "
        "internal hover control is active"
    )
    print(
        "[Rflyarm] gripper: /joint_command and /joint_states expose the "
        "master-joint position normalized to [-1, +1] "
        "(-1 closes, +1 opens; intermediate values are valid); internally "
        "the command is mapped to [-pi/6, +pi/6] rad and drives "
        f"{gripper.master_joint_name}; PhysX mimics couple followers "
        f"{gripper.joint_names[1:]}"
    )
    print(
        "[Rflyarm] arm: /joint_command accepts position targets in radians for "
        f"{flight_arm.joint_names}"
    )
    print(
        "[Rflyarm] arm: USD tendon/mimic constraints resolve passive joints "
        f"{flight_arm.follower_joint_names}; they are published read-only"
    )
    initial_joint_positions = getattr(robot.data.joint_pos, "torch", robot.data.joint_pos)
    initial_joint_positions = initial_joint_positions[0].detach().cpu().tolist()
    print(
        "[Rflyarm] initial joint positions (rad): "
        + ", ".join(
            f"{name}={position:.9f}"
            for name, position in zip(robot.joint_names, initial_joint_positions)
        )
    )

    def request_takeoff() -> bool:
        """Keep the already-airborne state unchanged for legacy task clients."""

        return False

    ros = RflyarmRos2Bridge(
        gripper_controller=gripper,
        arm_controller=flight_arm,
        flight_controller=flight,
        camera_streams=(
            {
                "camera": hand_camera,
                "topic_prefix": "/hand_camera",
                "frame_id": "hand_camera_optical_frame",
            },
            {
                "camera": head_camera,
                "topic_prefix": "/head_camera",
                "frame_id": "head_camera_optical_frame",
            },
        ),
        request_takeoff=request_takeoff,
        takeoff_enabled=lambda: takeoff_active,
        ceiling_bulb=ceiling_bulb,
    )
    measured_tcp_position_b, _measured_tcp_quaternion_b = (
        flight_arm.measured_end_effector_pose()
    )
    update_arm_ee_marker(
        arm_ee_marker,
        robot,
        flight.body_id,
        measured_tcp_position_b[0],
    )
    step = 0
    try:
        while simulation_app.is_running():
            ros.process_commands()
            # ROS callbacks only enqueue task commands.  Execute them here,
            # from the simulator's physics thread, before the next state
            # update so bulb/platform PhysX mutations are synchronized.
            ros.process_task_commands()
            ros.update_arm_trajectory(sim_dt)
            robot.set_joint_position_target_index(
                target=joint_hold_target, joint_ids=locked_joint_ids
            )
            flight_arm.update(sim_dt)
            # Ramp the gripper drive target toward its commanded goal instead
            # of letting a ROS command jump it in a single step.
            gripper.update(sim_dt)

            if takeoff_active:
                # The platform is stabilized by the simulator's internal
                # feedback controller.  ACT sends only the arm command.
                dynamics.apply_wrench(flight.compute())
            else:
                dynamics.idle()

            scene.write_data_to_sim()
            rotor_visualizer.advance(dynamics.last_applied, sim_dt)
            render_due = (step + 1) % RENDER_INTERVAL == 0
            sim.step(render=False)
            scene.update(sim_dt)
            if render_due:
                # Both cameras sample only on a render tick, and their
                # ``update_period`` matches the render cadence
                # (PHYSICS_DT * RENDER_INTERVAL).  Syncing their poses every
                # physics step would therefore write four poses that are
                # overwritten before anything reads them.  Keep these calls
                # ahead of ``sim.render()`` so the frame is still taken from
                # the current physical pose.  If the camera period and the
                # render interval ever stop matching, this must move back to
                # every step.
                update_depth_camera_pose(
                    robot,
                    hand_camera,
                    flight_arm.end_effector_body_id,
                    hand_camera_offset_position,
                    hand_camera_offset_quaternion,
                )
                update_depth_camera_pose(
                    robot,
                    head_camera,
                    flight.body_id,
                    head_camera_offset_position,
                    head_camera_offset_quaternion,
                )
                ceiling_visual_state = sample_ceiling_visualization_state(scene)
                ceiling_bulb.observe(ceiling_visual_state.wrapped_angle_rad)
                update_ceiling_bulb_grasp_ring(
                    ceiling_visual_state,
                    ceiling_bulb_grasp_ring,
                )
                update_ceiling_angle_markers(
                    ceiling_visual_state,
                    ceiling_angle_markers,
                    show_current=ceiling_bulb.angle_marker_visible,
                )
                measured_tcp_position_b, _measured_tcp_quaternion_b = (
                    flight_arm.measured_end_effector_pose()
                )
                update_arm_ee_marker(
                    arm_ee_marker,
                    robot,
                    flight.body_id,
                    measured_tcp_position_b[0],
                )
                rotor_visualizer.sync_to_usd()
                sim.render()
            step += 1
            ros.publish_states(
                sim_time_ns=round(step * sim_dt * 1_000_000_000),
                dt=sim_dt,
            )
    finally:
        ros.shutdown()


def main(simulation_app) -> None:
    """Build the fixed scene and enter the simulation loop."""

    sim_cfg = sim_utils.SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=RENDER_INTERVAL,
        device=DEVICE,
    )
    sim = SimulationContext(sim_cfg)
    compose_scene_layout(sim.stage)
    sim.set_camera_view(eye=VIEW_EYE, target=VIEW_TARGET)

    scene = InteractiveScene(RflyarmSceneCfg(num_envs=1, env_spacing=0.0))
    ceiling_bulb_joint = define_ceiling_bulb_joint(sim.stage)
    sim.reset()
    scene.update(0.0)
    robot = scene["rflyarm"]
    # Isaac Lab stores ``InitialStateCfg.joint_pos`` as articulation defaults;
    # it does not automatically write those defaults into an already-authored
    # USD articulation on a standalone scene reset.  Apply the complete joint
    # state here, before any controller is constructed or the main simulation
    # loop starts.  In particular this makes the gripper's physical state
    # (+pi/6, -pi/6, -pi/6, -pi/6, +pi/6, +pi/6) correspond to the normalized
    # open endpoint gripper=+1 from the very first observation.
    initial_joint_positions = getattr(
        robot.data.default_joint_pos,
        "torch",
        robot.data.default_joint_pos,
    )
    initial_joint_velocities = getattr(
        robot.data.default_joint_vel,
        "torch",
        robot.data.default_joint_vel,
    )
    initial_joint_positions = initial_joint_positions.clone()
    initial_joint_velocities = initial_joint_velocities.clone()
    robot.write_joint_state_to_sim_index(
        position=initial_joint_positions,
        velocity=initial_joint_velocities,
    )
    robot.set_joint_position_target_index(target=initial_joint_positions)
    robot.set_joint_velocity_target_index(target=initial_joint_velocities)
    scene.update(0.0)
    initial_airborne_pose = _initial_airborne_pose_from_environment()
    # The hover runtime never creates a platform lock.  If the launcher did
    # not provide an explicit pose, use the same airborne hover default rather
    # than consulting the authored fixed-platform pose (or any lock helper).
    initial_body_pose_values = (
        initial_airborne_pose
        if initial_airborne_pose is not None
        else DEFAULT_AIRBORNE_POSE
    )
    initial_body_pose = torch.tensor(
        initial_body_pose_values,
        device=robot.device,
        dtype=torch.float32,
    ).reshape(1, 7).repeat(robot.num_instances, 1)
    # Reset can immediately resolve the vehicle's floor contact in Fabric.
    # Before the external lock exists, restore either the authored pose or the
    # explicitly requested fixed ceiling pose and clear all root motion.
    robot.write_root_pose_to_sim_index(root_pose=initial_body_pose)
    robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(
            (robot.num_instances, 6),
            device=robot.device,
            dtype=torch.float32,
        )
    )
    scene.update(0.0)
    if initial_airborne_pose is not None:
        print(
            "[Rflyarm] airborne initial platform pose applied: "
            f"position={initial_body_pose_values[:3]}, "
            f"orientation_xyzw={initial_body_pose_values[3:]}"
        )
    ceiling_bulb = CeilingBulbMechanism(
        joint=ceiling_bulb_joint,
        socket=scene["ceiling_socket"],
        bulb=scene["ceiling_bulb"],
    )
    ceiling_bulb.reset()
    print("[Rflyarm] Isaac Lab scene setup complete")
    run_simulator(
        simulation_app,
        sim,
        scene,
        ceiling_bulb,
        initial_airborne_pose=initial_airborne_pose,
    )
