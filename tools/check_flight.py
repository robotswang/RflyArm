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
from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, FRAMES, TOPICS


def command_endpoints_ready(node):
    """DDS may discover the state publisher before both command subscriptions."""
    ready = True
    for topic in (TOPICS.task_command, TOPICS.drone_command_velocity):
        names = [sub.node_name for sub in node.get_subscriptions_info_by_topic(topic)]
        # Fast DDS may discover the endpoint before its ROS node metadata.
        # Never publish until the only subscriber has the expected name.
        if not names or names == ["_NODE_NAME_UNKNOWN_"]:
            ready = False
        elif names != ["rflyarm_bridge"]:
            raise RuntimeError(f"Unexpected simulation subscribers on {topic}: {names}")
    return ready


def main():
    # Allocate a separate local domain. Refuse to drive any pre-existing node.
    os.environ.update(ROS_DOMAIN_ID="168", RMW_IMPLEMENTATION="rmw_fastrtps_cpp")
    if sys.platform == "win32":
        os.environ.pop("ROS_LOCALHOST_ONLY", None)
        os.environ.pop("ROS_STATIC_PEERS", None)
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    else:
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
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
            [sys.executable, str(ROOT / "run.py"), "sim", "--viz", "none", "--no-cameras", "--no-lidar"],
            start_new_session=sys.platform != "win32",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
        )
        state = {}
        modes = set()

        def task(msg):
            state.update(json.loads(msg.data))
            modes.add(state["flight_control_mode"])

        feedback_depth = DEFAULT_PUBLISH_CONFIG.state_queue_depth
        node.create_subscription(String, TOPICS.task_state, task, feedback_depth)
        node.create_subscription(
            PoseStamped, TOPICS.drone_pose, lambda m: state.update(z=m.pose.position.z), feedback_depth
        )
        takeoff = node.create_publisher(
            String, TOPICS.task_command, DEFAULT_PUBLISH_CONFIG.task_command_queue_depth
        )
        velocity = node.create_publisher(
            TwistStamped, TOPICS.drone_command_velocity,
            DEFAULT_PUBLISH_CONFIG.velocity_command_queue_depth,
        )

        def wait(label, predicate, timeout=30):
            deadline = time.monotonic() + timeout
            while not predicate():
                if sim.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{label} failed: {state}, modes={modes}")
                rclpy.spin_once(node, timeout_sec=0.05)
            print(f"PASS {label}", flush=True)

        wait("locked startup", lambda: state.get("platform_locked") and "z" in state, 180)
        wait("command endpoints", lambda: command_endpoints_ready(node), 10)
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
