"""Bind a reset scene to controllers, visualization and optional ROS sensors."""

from __future__ import annotations

from contextlib import ExitStack
import os
import signal
import sys

from simulation.config import RENDER_INTERVAL
from simulation.engine.loop import run_loop
from simulation.engine.profile import RuntimeProfile
from simulation.engine.scene import build_scene
from simulation.engine.vehicle import Vehicle
from simulation.sensors.cameras import mount_cameras


class SceneMarkers:
    def __init__(self, stage, scene, bulb):
        from simulation.visualization import markers

        self.markers = markers
        self.bulb = bulb
        self.ee = markers.add_arm_ee_marker(stage)
        self.angles = markers.add_ceiling_angle_markers(stage)
        self.ring = markers.add_ceiling_bulb_grasp_ring(stage)
        self.update_ceiling(scene, observe=False)

    def update_ceiling(self, scene, *, observe=True) -> None:
        state = self.markers.sample_ceiling_visualization_state(scene)
        if observe:
            self.bulb.observe(state.wrapped_angle_rad)
        self.markers.update_ceiling_bulb_grasp_ring(state, self.ring)
        self.markers.update_ceiling_angle_markers(
            state,
            self.angles,
            show_current=self.bulb.angle_marker_visible,
        )

    def update_arm(self, vehicle) -> None:
        position, _ = vehicle.arm.measured_end_effector_pose()
        self.markers.update_arm_ee_marker(
            self.ee,
            vehicle.robot,
            vehicle.flight.body_id,
            position[0],
        )


def _describe(vehicle, dt, profile, *, ros_enabled=True) -> None:
    robot, flight, arm, gripper = vehicle.robot, vehicle.flight, vehicle.arm, vehicle.gripper
    print(f"[Rflyarm] bodies ({robot.num_bodies}): {robot.body_names}")
    print(f"[Rflyarm] joints ({robot.num_joints}): {robot.joint_names}")
    print(f"[Rflyarm] total mass: {flight.mass_kg:.6f} kg")
    print(
        f"[Rflyarm] timing: physics_dt={dt:.9f}s "
        f"physics_hz={1.0 / dt:.3f} render_interval={RENDER_INTERVAL}"
    )
    position, orientation, _, _ = flight.state()
    print(f"[Rflyarm] initial flight-body position: {position[0].tolist()}")
    print(f"[Rflyarm] initial flight-body quaternion xyzw: {orientation[0].tolist()}")
    if not ros_enabled:
        mode = "internal hover control active" if vehicle.active else "platform locked at initial pose"
        print(f"[Rflyarm] ROS 2 and RTX lidar disabled; {mode}")
        return
    if vehicle.active:
        print(
            "[Rflyarm] takeoff: vehicle initialized airborne at the configured pose; "
            "internal hover control is active"
        )
    else:
        print(
            "[Rflyarm] takeoff: waiting for /task/command action=takeoff; "
            "vehicle fixed at its initial pose and rotors idle"
        )
    print(
        "[Rflyarm] gripper: /joint_command and /joint_states expose the "
        "master-joint position normalized to [-1, +1] "
        "(-1 closes, +1 opens; intermediate values are valid); internally "
        "the command is mapped to [-pi/6, +pi/6] rad and drives "
        f"{gripper.master_joint_name}; PhysX mimics couple followers {gripper.joint_names[1:]}"
    )
    print(f"[Rflyarm] arm: /joint_command accepts position targets in radians for {arm.joint_names}")
    if profile.arm_command_speed_rad_s is not None and profile.arm_physics_speed_rad_s is not None:
        print(
            "[Rflyarm] hover arm limits: "
            f"command={profile.arm_command_speed_rad_s:.3f} rad/s, "
            f"physical={profile.arm_physics_speed_rad_s:.3f} rad/s, "
            f"cartesian_velocity_scale={arm.max_speed_rad_s:.3f}, "
            f"cartesian_acceleration_scale={arm.max_speed_rad_s**2:.3f}"
        )
    print(
        "[Rflyarm] arm: USD tendon/mimic constraints resolve passive joints "
        f"{arm.follower_joint_names}; they are published read-only"
    )
    joints = robot.data.joint_pos
    positions = getattr(joints, "torch", joints)[0].detach().cpu().tolist()
    print(
        "[Rflyarm] initial joint positions (rad): "
        + ", ".join(f"{name}={value:.9f}" for name, value in zip(robot.joint_names, positions))
    )


def _stop_on_signal(resources: ExitStack):
    """Finish the current physics step before closing ROS and Kit."""
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGBREAK"):
        signals.append(signal.SIGBREAK)
    for sig in signals:
        previous = signal.signal(sig, request_stop)
        resources.callback(signal.signal, sig, previous)
    return lambda: stopping


def _bridge_class():
    from simulation.ros.bridge import RflyarmRos2Bridge

    return RflyarmRos2Bridge


def run_scene(app, sim, scene, bulb, platform_joint, profile: RuntimeProfile) -> None:
    ros_enabled = os.environ.get("RFLYARM_NO_ROS") != "1"
    # Keep Ubuntu's original import order. On Windows the native Kit bridge
    # can reload rclpy, so bind the application QoS classes after it starts.
    bridge_class = _bridge_class() if ros_enabled and sys.platform != "win32" else None
    from simulation.visualization.rotors import RotorVisualizer
    from simulation.world.scene_config import ROTOR_VISUALS_ROOT

    robot = scene["rflyarm"]
    markers = SceneMarkers(sim.stage, scene, bulb)
    dt = sim.get_physics_dt()
    vehicle = Vehicle(robot, dt, profile, platform_joint)
    rotors = RotorVisualizer(
        stage=sim.stage,
        rotor_visuals_root=ROTOR_VISUALS_ROOT,
        device=robot.device,
        robot=robot,
    )
    rotors.sync_to_usd()
    body_id = vehicle.flight.body_id
    cameras = mount_cameras(sim.stage, scene, profile, vehicle.arm.end_effector_body_id, body_id)
    _describe(vehicle, dt, profile, ros_enabled=ros_enabled)

    # Always release native RTX writers before destroying their ROS context.
    with ExitStack() as resources:
        stop_requested = _stop_on_signal(resources)
        ros = None
        if ros_enabled:
            if profile.lidar:
                from simulation.world.lidar_mount import FlightLidar, LidarTransforms

                # The native bridge probes rclpy during extension initialization.
                # Let it finish before our application creates its own ROS context.
                FlightLidar.enable_extensions(app)
            if bridge_class is None:
                bridge_class = _bridge_class()
            ros = bridge_class(
                gripper_controller=vehicle.gripper,
                arm_controller=vehicle.arm,
                flight_controller=vehicle.flight,
                camera_streams=cameras.streams,
                request_takeoff=vehicle.request_takeoff,
                takeoff_enabled=lambda: vehicle.active,
                ceiling_bulb=bulb,
                synchronized_state_queue_depth=profile.synchronized_state_queue_depth,
                camera_queue_depth=profile.camera_queue_depth,
                camera_reliability=profile.camera_reliability,
            )
            resources.callback(ros.shutdown)
        markers.update_arm(vehicle)
        lidar = lidar_tf = None
        if ros is not None and profile.lidar:
            lidar = FlightLidar(app, sim.stage, robot, body_id)
            resources.callback(lidar.close)
            lidar_tf = LidarTransforms(ros.node, robot, body_id)
        manager = None
        if ros is not None:
            from simulation.ros.management import SimulationManager

            manager = SimulationManager(
                ros, sim, scene, vehicle, profile, bulb, platform_joint, rotors, markers,
            )
        run_loop(
            app,
            sim,
            scene,
            dt=dt,
            vehicle=vehicle,
            ros=ros,
            cameras=cameras,
            markers=markers,
            rotors=rotors,
            lidar=lidar,
            lidar_tf=lidar_tf,
            stop_requested=stop_requested,
            manager=manager,
        )


def launch(app, profile: RuntimeProfile) -> None:
    run_scene(app, *build_scene(profile), profile)
