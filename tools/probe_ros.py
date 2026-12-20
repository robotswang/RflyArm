"""Passive ROS 2 graph, simulation clock and synchronized feedback probe."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message


def observe(node, seconds, timeout):
    stamps = defaultdict(list)
    frames = {}
    started = time.monotonic()
    subscriptions = set()
    begin = None
    while time.monotonic() - started < timeout:
        if begin and time.monotonic() - begin >= seconds:
            break
        if not begin:
            for topic, types in node.get_topic_names_and_types():
                if topic in subscriptions or topic not in {
                    "/clock",
                    "/drone/pose",
                    "/drone/velocity",
                    "/joint_states",
                    "/arm/joint_velocity",
                    "/tf",
                    "/lidar/points",
                    "/head_camera/color/image_raw",
                    "/hand_camera/color/image_raw",
                }:
                    continue

                def sample(message, name=topic):
                    if name == "/clock":
                        stamp = message.clock
                    else:
                        header = (message.transforms[0] if name == "/tf" else message).header
                        frames[name] = header.frame_id
                        stamp = header.stamp
                    stamps[name].append(stamp.sec * 10**9 + stamp.nanosec)

                publishers = node.get_publishers_info_by_topic(topic)
                if not publishers:
                    continue
                # A best-effort reader can lose fragmented large messages even on
                # localhost. Request reliable delivery where the writer offers it.
                reliable = all(
                    p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in publishers
                )
                qos = QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
                )
                node.create_subscription(get_message(types[0]), topic, sample, qos)
                subscriptions.add(topic)
            if len(stamps["/drone/pose"]) >= 40:
                begin = time.monotonic()
                stamps.clear()
        rclpy.spin_once(node, timeout_sec=0.05)
    if not begin or time.monotonic() - begin < seconds or len(stamps["/clock"]) < 2:
        raise RuntimeError("Did not receive enough simulated time and pose samples")
    duration = time.monotonic() - begin
    graph = {}
    for topic, types in node.get_topic_names_and_types():
        if topic in {"/parameter_events", "/rosout"}:
            continue
        for mode, info in (
            ("pub", node.get_publishers_info_by_topic),
            ("sub", node.get_subscriptions_info_by_topic),
        ):
            for endpoint in info(topic):
                if endpoint.node_name == node.get_name():
                    continue
                qos = endpoint.qos_profile
                graph[mode + " " + topic] = [
                    endpoint.topic_type,
                    qos.reliability.name,
                    qos.durability.name,
                ]
    clock = stamps["/clock"]
    common = set.intersection(
        *(
            set(stamps[n])
            for n in ("/drone/pose", "/drone/velocity", "/arm/joint_velocity", "/joint_states")
        )
    )
    cloud_times = stamps.get("/lidar/points", [])
    tf_times = stamps.get("/tf", [])
    nearest_tf_ns = [
        min(abs(t - cloud) for t in tf_times)
        for cloud in cloud_times
        if tf_times and min(tf_times) <= cloud <= max(tf_times)
    ]
    common_rgb = common.intersection(
        stamps.get("/head_camera/color/image_raw", []), stamps.get("/hand_camera/color/image_raw", [])
    )
    stamp_steps = {topic: sorted({b - a for a, b in zip(seq, seq[1:])}) for topic, seq in stamps.items()}
    return dict(
        synchronized_rgb=len(common_rgb),
        stamp_steps_ns=stamp_steps,
        nearest_tf_ns=nearest_tf_ns,
        graph=graph,
        frames=frames,
        samples={n: len(t) for n, t in stamps.items()},
        synchronized=len(common),
        cloud_tf_matches=len(set(stamps["/tf"]) & set(stamps["/lidar/points"])),
        rtf=(clock[-1] - clock[0]) / 1e9 / duration,
        seconds=duration,
    )


def check_topic_names(node, baseline, timeout):
    """Wait for discovery without assuming a message type, QoS or timestamp."""
    expected = {key.split(" ", 1)[1] for key in baseline["graph"]}
    deadline = time.monotonic() + timeout
    while True:
        actual = {name for name, _ in node.get_topic_names_and_types()} - {
            "/parameter_events", "/rosout",
        }
        if expected <= actual or time.monotonic() >= deadline:
            break
        rclpy.spin_once(node, timeout_sec=0.1)
    if expected != actual:
        raise SystemExit(
            f"ROS topics differ: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    return sorted(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--topics-only", action="store_true",
        help="Compare only topic names with --baseline, ignoring types, QoS and frames",
    )
    args = parser.parse_args()
    if args.topics_only and not args.baseline:
        parser.error("--topics-only requires --baseline")
    rclpy.init(args=[])
    node = rclpy.create_node("rflyarm_probe")
    try:
        if args.topics_only:
            baseline = json.loads(args.baseline.read_text())
            topics = check_topic_names(node, baseline, args.timeout)
            print(json.dumps({"topics": topics}, indent=2))
            return
        result = observe(node, args.seconds, args.timeout)
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["synchronized"]:
            raise SystemExit("No synchronized state received")
        if args.baseline:
            previous = json.loads(args.baseline.read_text())
            for key in ("graph", "frames"):
                if result[key] != previous[key]:
                    raise SystemExit(f"ROS {key} differs from baseline")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
