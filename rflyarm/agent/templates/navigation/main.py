"""仅用于 RflyArm 专用仿真域。在开阔区域起飞并跟踪一个 map 航点。"""

import json
import math
import os
from pathlib import Path
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

TARGET = (0.35, 0.0, 1.2)  # map 坐标，单位为米


class Flight:
    def __init__(self, node):
        self.node = node
        self.received = {}
        self.task = {}
        self.pose_time = -1.0
        self.position = self.velocity = None
        self.command = node.create_publisher(String, "/task/command", 10)
        self.goal = node.create_publisher(PoseStamped, "/drone/cmd_pose", 1)
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for msg_type, topic, callback in (
            (String, "/task/states", self.on_state),
            (PoseStamped, "/drone/pose", self.on_pose),
            (TwistStamped, "/drone/velocity", self.on_velocity),
        ):
            node.create_subscription(msg_type, topic, callback, latest)

    def on_state(self, msg):
        self.task = json.loads(msg.data)
        self.received["state"] = time.monotonic()

    def on_pose(self, msg):
        stamp = msg.header.stamp
        t = stamp.sec + stamp.nanosec * 1e-9
        if t > self.pose_time:
            p = msg.pose.position
            self.position = (p.x, p.y, p.z)
            self.pose_time = t
            self.received["pose"] = time.monotonic()

    def on_velocity(self, msg):
        v = msg.twist.linear
        self.velocity = (v.x, v.y, v.z)
        self.received["velocity"] = time.monotonic()

    def check_feedback(self):
        if time.monotonic() - min(self.received.values()) > 3:
            raise RuntimeError("仿真反馈已过期，停止发送指令")
        if not all(math.isfinite(v) for v in (*self.position, *self.velocity)):
            raise RuntimeError("仿真位置或速度无效")
        if self.task.get("angular_limit_latched"):
            raise RuntimeError("仿真角度保护已触发")
        if self.command.get_subscription_count() != 1 or self.goal.get_subscription_count() != 1:
            raise RuntimeError("仿真控制端点缺失或不唯一")

    def connect(self):
        deadline = time.monotonic() + 20
        while len(self.received) < 3 or not all(
            pub.get_subscription_count() for pub in (self.command, self.goal)
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError("等待仿真状态或指令接收端超时")
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.check_feedback()

    def flying(self):
        return (
            self.task.get("takeoff_enabled") is True
            and self.task.get("platform_locked") is False
            and self.task.get("flight_control_mode") == "position"
        )

    def wait_for_position(self, target, taking_off=False):
        stable_since = None
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            self.check_feedback()
            if not self.flying():
                if taking_off:
                    continue  # 等待起飞指令生效
                raise RuntimeError("飞行状态改变，终止导航")
            taking_off = False
            error = math.dist(self.position, target)
            if error > 0.03 or math.hypot(*self.velocity) > 0.05:
                stable_since = None
            elif stable_since is None:
                stable_since = self.pose_time
            elif self.pose_time - stable_since >= 0.2:
                return error
        raise TimeoutError(f"未能稳定到达 {target}")

    def run(self):
        self.connect()
        takeoff = self.task.get("takeoff_enabled") is False
        if takeoff:
            if self.task.get("platform_locked") is not True:
                raise RuntimeError("地面状态异常，请重启仿真")
            print("从地面起飞，等待平台在 1 米处稳定", flush=True)
            self.command.publish(String(data=json.dumps({"action": "takeoff"})))
            self.wait_for_position((0, 0, 1), taking_off=True)

        self.check_feedback()
        if not self.flying():
            raise RuntimeError("平台未处于解锁的位置控制模式")
        msg = PoseStamped()
        msg.header.frame_id = "map"
        p = msg.pose.position
        p.x, p.y, p.z = TARGET
        msg.pose.orientation.w = 1.0
        print(f"飞往 {TARGET}，等待位置和速度稳定", flush=True)
        self.goal.publish(msg)
        error = self.wait_for_position(TARGET)
        print(f"到达航点，位置误差 {error:.3f} m")
        return {
            "takeoff_sent": takeoff,
            "target_position_m": TARGET,
            "final_position_m": self.position,
            "position_error_m": error,
            "speed_mps": math.hypot(*self.velocity),
        }


def main():
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or int(os.environ.get("ROS_DOMAIN_ID", 0)) <= 0:
        raise RuntimeError("请在 RflyArm 专用本机仿真域运行")
    x, y, z = TARGET
    if not (abs(x) <= 1 and abs(y) <= 1 and 0.8 <= z <= 2.5):
        raise ValueError("航点超出示例范围")
    output = Path(os.environ["RFLYARM_OUTPUT"])
    rclpy.init()
    node = rclpy.create_node("project_waypoint")
    try:
        metrics = Flight(node).run()
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
