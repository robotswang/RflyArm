"""Small ROS 2 sensor helpers available inside RflyArm project runs."""
from contextlib import contextmanager
import json
import os
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String

from _rfly_flight import Flight
from _rfly_points import read_xyz


@contextmanager
def _node(name):
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or int(os.environ.get("ROS_DOMAIN_ID", 0)) <= 0:
        raise RuntimeError("需要 RflyArm 独立本机仿真域")
    rclpy.init(args=[])
    node = rclpy.create_node(name)
    try:
        yield node
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _wait(node, ready, label, timeout=25):
    deadline = time.monotonic() + timeout
    while not ready():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"等待{label}超时")
        rclpy.spin_once(node, timeout_sec=0.1)


def camera(which="hand"):
    """Return a fresh BGR uint8 frame. Call outside an existing ROS context."""
    if which not in ("hand", "head"):
        raise ValueError("相机须为 hand 或 head")
    frame = None

    def receive(msg):
        nonlocal frame
        if msg.encoding != "rgb8":
            raise ValueError(f"不支持相机编码 {msg.encoding}")
        rgb = np.ndarray((msg.height, msg.width, 3), dtype=np.uint8,
                         buffer=msg.data, strides=(msg.step, 3, 1))
        if rgb.any():
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    with _node("project_camera") as node:
        topic = f"/{which}_camera/color/image_raw"
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(Image, topic, receive, qos)
        _wait(node, lambda: frame is not None, topic)
    return frame


def _route(points):
    goals = []
    for p in points:
        if len(p) != 3 or len(goals) >= 12:
            raise ValueError("请输入最多 12 个三维航点")
        x, y, z = map(float, p)
        if not (abs(x) <= 1 and abs(y) <= 1 and 0.8 <= z <= 2.5):
            raise ValueError("仿真航点范围 |x|,|y| ≤ 1 m，0.8 ≤ z ≤ 2.5 m")
        goals.append((x, y, z))
    if not goals:
        raise ValueError("至少需要一个航点")
    return goals


def fly_scans(waypoints, on_scan):
    """Fly a short simulated route and deliver successive XYZ scans only.

    Flight uses simulator feedback for control. No simulator pose is passed
    to the mapping callback. Take a scan before issuing the first waypoint.
    """
    goals = _route(waypoints)
    if not callable(on_scan):
        raise ValueError("请提供接收点云的回调")
    count = 0
    last_stamp = -1
    last_cloud = 0.0

    def scan(msg):
        nonlocal count, last_stamp, last_cloud
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if stamp <= last_stamp or not msg.width or not msg.height:
            return
        if msg.header.frame_id != "lidar_link":
            raise ValueError("预期 lidar_link 坐标系")
        points = read_xyz(msg)
        if len(points):
            on_scan(points)
            last_stamp, last_cloud = stamp, time.monotonic()
            count += 1
            if count == 1 or count % 10 == 0:
                print(f"已接收 {count} 帧激光点云", flush=True)

    with _node("project_lidar_survey") as node:
        flight = Flight(node)
        flight.connect()
        if flight.task.get("takeoff_enabled") is False:
            if flight.task.get("platform_locked") is not True:
                raise RuntimeError("请先检查地面锁定状态")
            flight.command.publish(String(data=json.dumps({"action": "takeoff"})))
            flight.wait_for_position((0, 0, 1), taking_off=True)
        if not flight.flying():
            raise RuntimeError("飞行平台需要处于位置控制模式")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(PointCloud2, "/lidar/points", scan, qos)
        _wait(node, lambda: count >= 2, "两帧有效点云")
        for i, target in enumerate(goals, 1):
            flight.check_feedback()
            if not flight.flying() or time.monotonic() - last_cloud > 6:
                raise RuntimeError("点云或飞行反馈已过期，停止后续航点")
            msg = PoseStamped()
            msg.header.frame_id = "map"
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = target
            msg.pose.orientation.w = 1.0
            print(f"航点 {i}/{len(goals)} · {target}", flush=True)
            flight.goal.publish(msg)
            flight.wait_for_position(target)
            n = count
            _wait(node, lambda: count > n, "航点处的新点云", timeout=10)
    return count
