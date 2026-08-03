"""Isaac Lab scene assembly and main simulation loop for Rflyarm."""

from __future__ import annotations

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
from simulation.world.platform_lock import (
    PlatformLock,
    authored_platform_body_pose,
    define_platform_lock_joint,
)
from simulation.robot.gripper_controller import FlightGripperController
from simulation.ros.bridge import RflyarmRos2Bridge
from simulation.visualization.rotors import RotorVisualizer
from simulation.config import (
    DEVICE,
    FLIGHT_TARGET_XY,
    PHYSICS_DT,
    RENDER_INTERVAL,
    TAKEOFF_ALTITUDE_M,
    VIEW_EYE,
    VIEW_TARGET,
)
from simulation.world.scene_config import ROTOR_VISUALS_ROOT, RflyarmSceneCfg
from simulation.world.stage_setup import compose_scene_layout
from simulation.world.camera_mount import update_depth_camera_pose
from simulation.visualization.markers import (
    add_arm_ee_marker,
    add_ceiling_angle_markers,
    add_ceiling_bulb_grasp_ring,
    sample_ceiling_visualization_state,
    update_arm_ee_marker,
    update_ceiling_angle_markers,
    update_ceiling_bulb_grasp_ring,
)


def run_simulator(
    simulation_app,
    sim: SimulationContext,
    scene: InteractiveScene,
    ceiling_bulb: CeilingBulbMechanism,
    platform_lock_joint,
) -> None:
    """Run the fixed flight scene until the Isaac Sim window is closed."""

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
    platform_lock = PlatformLock(robot=robot, joint=platform_lock_joint)

    flight = FlightController(
        robot=robot,
        dt=sim_dt,
        target=(FLIGHT_TARGET_XY[0], FLIGHT_TARGET_XY[1], TAKEOFF_ALTITUDE_M, 0.0),
        platform_lock=platform_lock,
    )
    dynamics = MultirotorDynamics(robot=robot, dt=sim_dt)
    takeoff_target = (
        FLIGHT_TARGET_XY[0],
        FLIGHT_TARGET_XY[1],
        TAKEOFF_ALTITUDE_M,
        0.0,
    )
    takeoff_active = False

    # Start fixed at the USD-authored pose. The controller is released only by
    # the dedicated ROS takeoff transition.
    initial_position, _initial_quaternion, _initial_velocity, _initial_angular_velocity = (
        flight.state()
    )
    flight.set_target(initial_position[0], yaw=0.0)
    flight.lock_platform()
    dynamics.idle()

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

    depth_camera = scene["depth_camera"]
    camera_offset_position = torch.tensor(
        depth_camera.cfg.offset.pos,
        device=robot.device,
        dtype=torch.float32,
    ).reshape(1, 3)
    camera_offset_quaternion = torch.tensor(
        depth_camera.cfg.offset.rot,
        device=robot.device,
        dtype=torch.float32,
    ).reshape(1, 4)
    update_depth_camera_pose(
        robot,
        depth_camera,
        flight.body_id,
        camera_offset_position,
        camera_offset_quaternion,
    )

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
        "[Rflyarm] takeoff: waiting for /task/command action=takeoff; "
        "vehicle fixed at its initial pose and rotors idle"
    )
    print(
        "[Rflyarm] gripper: command 0.0 closes and 1.0 opens; "
        "the public command drives "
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
        """Release the initial hold and track the fixed one-metre target."""

        nonlocal takeoff_active
        if takeoff_active:
            return False
        flight.unlock_platform()
        flight.set_target(takeoff_target[:3], yaw=takeoff_target[3])
        takeoff_active = True
        print(
            "[Rflyarm] takeoff command accepted: target="
            f"{takeoff_target[:3]} yaw={takeoff_target[3]:.3f}"
        )
        return True

    ros = RflyarmRos2Bridge(
        gripper_controller=gripper,
        arm_controller=flight_arm,
        flight_controller=flight,
        depth_camera=depth_camera,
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

            if takeoff_active:
                dynamics.apply_wrench(flight.compute())
            else:
                dynamics.idle()

            scene.write_data_to_sim()
            rotor_visualizer.advance(dynamics.last_applied, sim_dt)
            render_due = (step + 1) % RENDER_INTERVAL == 0
            sim.step(render=False)
            scene.update(sim_dt)
            update_depth_camera_pose(
                robot,
                depth_camera,
                flight.body_id,
                camera_offset_position,
                camera_offset_quaternion,
            )
            if render_due:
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
    # (+0.5, -0.5, -0.5, -0.5, +0.5, +0.5) correspond to the open logical
    # state gripper=1.0 from the very first observation.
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
    authored_body_pose = torch.tensor(
        authored_platform_body_pose(sim.stage),
        device=robot.device,
        dtype=torch.float32,
    ).reshape(1, 7).repeat(robot.num_instances, 1)
    # Reset can immediately resolve the vehicle's floor contact in Fabric,
    # while USD keeps the authored pose used to validate a newly created
    # world joint.  Restore that pose once, before the external lock exists,
    # so the live body and both joint frames start from the same transform.
    robot.write_root_pose_to_sim_index(root_pose=authored_body_pose)
    robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(
            (robot.num_instances, 6),
            device=robot.device,
            dtype=torch.float32,
        )
    )
    scene.update(0.0)
    platform_lock_joint = define_platform_lock_joint(sim.stage)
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
        platform_lock_joint,
    )
