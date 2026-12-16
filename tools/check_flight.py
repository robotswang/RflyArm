"""Run a headless simulator on a private localhost graph, test takeoff and braking."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rflyarm.launch.process import stop_simulator
from simulation.ros.contract import FRAMES, TOPICS


def main():
    # Allocate a separate local domain. Refuse to drive any pre-existing node.
    os.environ.update(ROS_DOMAIN_ID="168", ROS_LOCALHOST_ONLY="1", RMW_IMPLEMENTATION="rmw_fastrtps_cpp")
    import rclpy
    from geometry_msgs.msg import PoseStamped, TwistStamped
    from std_msgs.msg import String

    rclpy.init(args=[])
    node = rclpy.create_node("rflyarm_simulation_test")
    sim = None
    try:
        time.sleep(1)
        if node.get_node_names() != [node.get_name()]:
            raise RuntimeError("Test domain is already in use")
        sim = subprocess.Popen(
            [str(ROOT / "rfly"), "sim", "--viz", "none", "--no-cameras", "--no-lidar"],
            start_new_session=True,
        )
        state = {}
        modes = set()

        def task(msg):
            state.update(json.loads(msg.data))
            modes.add(state["flight_control_mode"])

        node.create_subscription(String, TOPICS.task_state, task, 10)
        node.create_subscription(
            PoseStamped, TOPICS.drone_pose, lambda m: state.update(z=m.pose.position.z), 10
        )
        takeoff = node.create_publisher(String, TOPICS.task_command, 10)
        velocity = node.create_publisher(TwistStamped, TOPICS.drone_command_velocity, 1)

        def wait(label, predicate, timeout=30):
            deadline = time.monotonic() + timeout
            while not predicate():
                if sim.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{label} failed: {state}, modes={modes}")
                rclpy.spin_once(node, timeout_sec=0.05)
            print(f"PASS {label}", flush=True)

        wait("locked startup", lambda: state.get("platform_locked") and "z" in state, 180)
        for topic in (TOPICS.task_command, TOPICS.drone_command_velocity):
            subs = node.get_subscriptions_info_by_topic(topic)
            if len(subs) != 1 or subs[0].node_name != "rflyarm_bridge":
                raise RuntimeError(f"Unexpected simulation subscribers: {topic}")
        takeoff.publish(String(data='{"action":"takeoff"}'))
        wait("takeoff", lambda: state["takeoff_enabled"] and state["z"] >= 0.9)
        cmd = TwistStamped()
        cmd.header.frame_id = FRAMES.map
        cmd.twist.linear.x = 0.1
        start = time.monotonic()
        while time.monotonic() - start < 1.5:
            velocity.publish(cmd)
            until = time.monotonic() + 0.05
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.01)
        wait("velocity mode", lambda: "velocity" in modes)
        wait("watchdog brake", lambda: "braking" in modes)
        wait("position hold", lambda: state["flight_control_mode"] == "position")
    finally:
        stop_simulator(sim)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
