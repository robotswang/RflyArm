"""Runtime synchronization for sensors attached to simulated rigid bodies."""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils


def update_depth_camera_pose(
    robot,
    camera,
    body_id: int,
    offset_position: torch.Tensor,
    offset_quaternion: torch.Tensor,
) -> None:
    """Follow the flight body because Fabric does not update visual children."""

    body_pose = robot.data.body_link_pose_w.torch[:, int(body_id)]
    camera_position, camera_quaternion = math_utils.combine_frame_transforms(
        body_pose[:, :3],
        body_pose[:, 3:],
        offset_position,
        offset_quaternion,
    )
    camera.set_world_poses(
        positions=camera_position,
        orientations=camera_quaternion,
        convention="ros",
    )


__all__ = ["update_depth_camera_pose"]
