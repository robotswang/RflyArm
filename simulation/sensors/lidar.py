"""Mount and publication settings shared by the native RTX writer and ROS TF."""

# FLU body coordinates, metres. Optical centre is 35 mm above the upper plate.
LIDAR_OFFSET_M = (-0.04, 0.14, 0.035)
LIDAR_FRAME = "lidar_link"
LIDAR_TOPIC = "/lidar/points"
LIDAR_HZ = 10.0


def read_body_pose(robot, body_id):
    """Sample directly on startup or when running outside the shared render loop."""

    data = robot.data.body_link_pose_w
    return getattr(data, "torch", data)[0, body_id].detach().cpu().tolist()
