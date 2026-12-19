"""Assemble and reset the common standalone scene before creating controllers."""

from __future__ import annotations

from simulation.config import DEVICE, PHYSICS_DT, RENDER_INTERVAL, VIEW_EYE, VIEW_TARGET
from simulation.engine.profile import RuntimeProfile


def simulation_config(device: str = DEVICE):
    """Pin Isaac Sim PhysX even when all visualizers and sensors are off."""

    from isaaclab.sim import SimulationCfg
    from isaaclab_isaacsim.physics import PhysxCfg

    return SimulationCfg(
        physics=PhysxCfg(),
        dt=PHYSICS_DT,
        render_interval=RENDER_INTERVAL,
        device=device,
    )


def reset_joints(robot) -> None:
    """Explicitly apply the authored joint defaults, including the open gripper."""

    pos = robot.data.default_joint_pos
    vel = robot.data.default_joint_vel
    pos = getattr(pos, "torch", pos).clone()
    vel = getattr(vel, "torch", vel).clone()
    robot.write_joint_state_to_sim_mask(position=pos, velocity=vel)
    robot.set_joint_position_target_index(target=pos)
    robot.set_joint_velocity_target_index(target=vel)


def reset_root(robot, pose: tuple[float, ...]) -> None:
    """Restore pose after floor contact resolution, before adding a platform lock."""

    import torch

    root = torch.tensor(pose, device=robot.device, dtype=torch.float32)
    robot.write_root_pose_to_sim_index(root_pose=root.reshape(1, 7).repeat(robot.num_instances, 1))
    robot.write_root_velocity_to_sim_index(root_velocity=root.new_zeros((robot.num_instances, 6)))


def build_scene(profile: RuntimeProfile):
    """Create Isaac objects only once Kit has initialized its extensions."""

    from isaaclab.sim import SimulationContext
    from isaaclab.utils import instantiate

    from simulation.world.ceiling_bulb import CeilingBulbMechanism, define_ceiling_bulb_joint
    from simulation.world.scene_config import RflyarmSceneCfg
    from simulation.world.stage_setup import compose_scene_layout

    # run_kit creates this singleton inside launch_simulation. Direct callers
    # which initialize Kit themselves can still assemble the same scene.
    sim = SimulationContext.instance()
    if sim is None:
        sim = SimulationContext(simulation_config())
    compose_scene_layout(sim.stage, arm_max_joint_velocity_rad_s=profile.arm_physics_speed_rad_s)
    import os

    if os.environ.get("RFLYARM_NO_ROS") != "1":
        from simulation.engine.episode import mount_socket
        from simulation.ros.contact_sensing import enable_contact_reports

        mount_socket(sim.stage)
        enable_contact_reports(sim.stage)
    sim.set_camera_view(eye=VIEW_EYE, target=VIEW_TARGET)
    cfg = RflyarmSceneCfg(num_envs=1, env_spacing=0.0)
    if not profile.cameras:
        cfg.hand_camera = cfg.head_camera = None
        print("[Rflyarm] RGB-D cameras disabled for this launch")
    elif profile.force_camera_update:
        cfg.lazy_sensor_update = True
    if profile.cameras and profile.camera_update_period_s is not None:
        cfg.hand_camera.update_period = cfg.head_camera.update_period = profile.camera_update_period_s
    scene = instantiate(cfg)
    bulb_joint = define_ceiling_bulb_joint(sim.stage)
    sim.reset()
    scene.update(0.0)
    robot = scene["rflyarm"]
    reset_joints(robot)
    scene.update(0.0)
    pose = profile.initial_pose
    if pose is None:
        from simulation.world.platform_lock import authored_platform_body_pose

        pose = authored_platform_body_pose(sim.stage)
    reset_root(robot, pose)
    scene.update(0.0)
    if profile.initial_pose is not None:
        mode = "airborne" if profile.airborne else "fixed"
        print(
            f"[Rflyarm] {mode} initial platform pose applied: "
            f"position={pose[:3]}, orientation_xyzw={pose[3:]}"
        )
    platform_joint = None
    if not profile.airborne:
        from simulation.world.platform_lock import define_platform_lock_joint

        platform_joint = define_platform_lock_joint(sim.stage)
    bulb = CeilingBulbMechanism(
        joint=bulb_joint,
        socket=scene["ceiling_socket"],
        bulb=scene["ceiling_bulb"],
    )
    bulb.reset()
    print("[Rflyarm] Isaac Lab scene setup complete")
    return sim, scene, bulb, platform_joint
