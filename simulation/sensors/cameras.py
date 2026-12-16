"""RGB-D mounts shared by the standalone and hover runtimes."""

from __future__ import annotations


class CameraRig:
    """Update both poses before any forced sampling to keep the images aligned."""

    def __init__(self, robot, update_pose, *, force_update: bool):
        self.robot = robot
        self.update_pose = update_pose
        self.force_update = force_update
        self.mounts = []
        self.streams = []

    def attach(self, name, camera, body_id) -> None:
        import torch

        offset = camera.cfg.offset
        position = torch.tensor(offset.pos, device=self.robot.device, dtype=torch.float32).reshape(1, 3)
        orientation = torch.tensor(offset.rot, device=self.robot.device, dtype=torch.float32).reshape(
            1, 4
        )
        mount = (camera, body_id, position, orientation)
        self.mounts.append(mount)
        self.streams.append(
            {
                "camera": camera,
                "topic_prefix": f"/{name}",
                "frame_id": f"{name}_optical_frame",
            }
        )
        self.update_pose(self.robot, *mount)

    def sync_for_render(self) -> None:
        for mount in self.mounts:
            self.update_pose(self.robot, *mount)
        # Hover collection uses a zero sensor period plus lazy updates. Force
        # sampling on integer render ticks to avoid float32 sensor clock drift.
        if self.force_update:
            for camera, *_ in self.mounts:
                camera.update(0.0, force_recompute=True)


def mount_cameras(stage, scene, profile, hand_body_id, head_body_id) -> CameraRig:
    from simulation.visualization.markers import add_depth_camera_body_marker
    from simulation.world.camera_mount import update_depth_camera_pose

    rig = CameraRig(scene["rflyarm"], update_depth_camera_pose, force_update=profile.force_camera_update)
    if profile.cameras:
        for name, body_id in (("hand_camera", hand_body_id), ("head_camera", head_body_id)):
            rig.attach(name, scene[name], body_id)
            if profile.camera_markers:
                add_depth_camera_body_marker(stage, f"/World/{name}")
    return rig
