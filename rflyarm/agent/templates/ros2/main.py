"""记录一段真实的仿真位姿，输出 CSV 轨迹。"""

import csv
import json
import math
import os
from pathlib import Path
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy

TOPIC = "/drone/pose"
SAMPLES = 30


def main():
    output = Path(os.environ["RFLYARM_OUTPUT"])
    samples = []

    def on_pose(msg):
        stamp = msg.header.stamp
        t = stamp.sec + stamp.nanosec * 1e-9
        p = msg.pose.position
        if samples and t <= samples[-1][0]:
            return
        if all(math.isfinite(v) for v in (p.x, p.y, p.z)):
            samples.append((t, p.x, p.y, p.z))

    rclpy.init()
    node = rclpy.create_node("project_pose_recorder")
    try:
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(PoseStamped, TOPIC, on_pose, latest)
        print(f"正在从 {TOPIC} 记录 {SAMPLES} 帧位姿", flush=True)
        deadline = time.monotonic() + 20
        while len(samples) < SAMPLES:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"只收到 {len(samples)} 帧，请检查仿真是否运行")
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    with (output / "trajectory.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sim_time_s", "x_m", "y_m", "z_m"])
        writer.writerows(samples)

    metrics = {
        "samples": len(samples),
        "duration_s": samples[-1][0] - samples[0][0],
        "final_position_m": samples[-1][1:],
        "max_altitude_m": max(row[3] for row in samples),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"轨迹已保存，末帧高度 {samples[-1][3]:.3f} m")


if __name__ == "__main__":
    main()
