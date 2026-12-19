"""ROS 2 client for the Chapter 7 platform and its teaching experiments."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def bootstrap(script):
    """Use the project's Windows Jazzy distribution without a shell setup step."""
    from rflyarm.launch.bootstrap import bootstrap_ros, isaac_paths

    python, _ = isaac_paths()
    if not python.is_file():
        raise SystemExit(f"Missing Isaac Lab Python: {python}. Check ISAACLAB_PATH or see docs/windows.md.")
    bootstrap_ros(script, "RFLYARM_CH07_ROS", sys.argv[1:])
    # Resolve Fast DDS before SciPy can load a conflicting Windows DLL.
    import rclpy  # noqa: F401


def add_session_arguments(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true",
                      help="Run without the default Isaac Sim window (e.g. over SSH)")
    mode.add_argument("--attach", action="store_true",
                      help="Reset a dedicated running standard simulator and keep its display mode")


class Session:
    """Operate one dedicated standard simulator. Only the owner stops its process."""

    def __init__(self, attach=False, *, headless=False, arm_position=None, view=None):
        self.attach = attach
        self.headless = headless
        self.arm_position = arm_position
        self.view = view
        self.child = self.node = self.status = None
        self.pubs, self.data, self.samples = {}, {}, []
        self.request = os.urandom(5).hex()
        self.seq = 0

    def __enter__(self):
        import rclpy
        from geometry_msgs.msg import PoseStamped, TwistStamped, WrenchStamped
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import Float64, Float64MultiArray, String

        self.ros, self.string = rclpy, String
        if not self.attach:
            os.environ["ROS_DOMAIN_ID"] = str(30 + int.from_bytes(os.urandom(2)) % 65)
            os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        rclpy.init(args=[])
        try:
            from rclpy.executors import SingleThreadedExecutor

            self.node = rclpy.create_node("ch07_" + self.request)
            self.executor = SingleThreadedExecutor()
            self.executor.add_node(self.node)
            for topic, kind in {
                "/sim/command": String, "/sim/config": String, "/task/command": String,
                "/arm/cmd_ee_pos": Float64MultiArray, "/gripper/cmd_position": Float64,
                "/drone/cmd_pose": PoseStamped, "/drone/cmd_wrench": WrenchStamped,
                "/drone/cmd_vel": TwistStamped,
            }.items():
                self.pubs[topic] = self.node.create_publisher(kind, topic, 10)
            for topic, kind in {
                "/sim/status": String, "/task/states": String, "/contact/states": String,
                "/drone/rotor_states": String, "/ground_truth/objects": String,
                "/drone/pose": PoseStamped, "/drone/velocity": TwistStamped, "/imu/data": Imu,
                "/gripper/wrench": WrenchStamped, "/joint_states": JointState,
                "/arm/ee_pos": Float64MultiArray, "/arm/ee_pos_world": Float64MultiArray,
            }.items():
                self.node.create_subscription(kind, topic, lambda msg, key=topic: self._read(key, msg), 64)
            if not self.attach:
                self._launch()
            self._wait(lambda: self.status and all(p.get_subscription_count() for p in self.pubs.values()),
                       15 if self.attach else 180, "standard simulator discovery")
            if self.status["scenario"] != "standard" or self.node.count_publishers("/sim/status") != 1:
                raise RuntimeError("Use one dedicated standard RflyArm simulator")
            self._request("/sim/command", action="pause")
            print(f"ROS ready, domain {os.getenv('ROS_DOMAIN_ID', '0')}", flush=True)
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def _launch(self):
        from rflyarm.launch.bootstrap import isaac_paths

        # A pre-existing bridge is never silently commandeered.
        until = time.monotonic() + 0.8
        while time.monotonic() < until:
            self.executor.spin_once(timeout_sec=0.05)
            if self.node.count_publishers("/sim/status"):
                raise RuntimeError("ROS domain in use. Retry or use --attach deliberately.")
        python = str(isaac_paths()[0])
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        if self.headless:
            args = [python, str(ROOT / "run.py"), "sim", "--viz", "none", "--no-cameras", "--no-lidar"]
        else:
            args = [python, str(Path(__file__).with_name("viewer.py"))]
            if self.view is not None:
                env["RFLYARM_CH07_VIEW"] = json.dumps(self.view, allow_nan=False)
            elif self.arm_position is not None:
                env["RFLYARM_CH07_ARM_POSITION"] = json.dumps(self.arm_position)
        self.child = subprocess.Popen(
            args, cwd=ROOT, env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )

    def __exit__(self, *_):
        from rflyarm.launch.process import stop_simulator

        try:
            if hasattr(self, "executor"):
                self.executor.shutdown()
            if self.node is not None:
                self.node.destroy_node()
            if self.ros.ok():
                self.ros.shutdown()
        finally:
            stop_simulator(self.child)

    def _read(self, topic, msg):
        value = json.loads(msg.data) if isinstance(msg, self.string) else msg
        if topic == "/sim/status":
            self.status = value
        elif topic == "/contact/states":
            self.samples.append(value)
        self.data[topic] = value

    def _wait(self, ready, timeout, label):
        until = time.monotonic() + timeout
        while not ready():
            if self.child is not None and self.child.poll() is not None:
                raise RuntimeError(f"Simulator exited with code {self.child.returncode}")
            if time.monotonic() >= until:
                raise TimeoutError(f"Timed out waiting for {label}")
            self.executor.spin_once(timeout_sec=0.05)

    def publish(self, topic, message):
        if isinstance(message, dict):
            message = self.string(data=json.dumps(message, allow_nan=False))
        self.pubs[topic].publish(message)
        # Keep action and step on opposite sides of a paused executor poll.
        if topic not in ("/sim/command", "/sim/config"):
            time.sleep(0.006)

    def _request(self, topic, **fields):
        self.seq += 1
        rid = f"{self.request}-{self.seq}"
        self.publish(topic, dict(fields, request_id=rid, episode_id=self.status["episode_id"]))
        self._wait(lambda: self.status["request_id"] == rid and self.status["result"] != "accepted",
                   max(15, fields.get("steps", 0) * 0.1), rid)
        if self.status["result"] != "applied":
            raise RuntimeError(f"{topic}: {self.status['error']}")
        return self.status

    def reset(self, **fields):
        defaults = dict(control_mode="internal", seed=0, wind_mps=[0, 0, 0],
                        external_force_n=[0, 0, 0], battery_scale=1, initial_pose=None,
                        target_offset_m=[0, 0, 0], imu_enabled=True, imu_noise_std=0,
                        gnss_enabled=True, gnss_noise_m=0, sensor_delay_ms=0,
                        mass_scale=1, inertia_scale=1, bulb_mass_kg=0.1,
                        light_scale=1, friction_scale=1)
        config = {**defaults, **fields}
        self._request("/sim/config", **config)
        status = self._advance(action="reset")
        if status["step"] or status["pending"] or any(status["config"][k] != v for k, v in config.items()):
            raise RuntimeError("Unexpected reset state or configuration")
        return status

    def step(self, steps):
        start = self.status["step"]
        status = self._advance(action="step", steps=steps)
        if status["step"] != start + steps:
            raise RuntimeError("Another client changed the simulation step")
        return status

    def _advance(self, **command):
        # Reset reuses a clock stamp. Check episode and step as well as time.
        self.data.clear()
        self.samples.clear()
        status = self._request("/sim/command", **command)
        frame = status["episode_id"], status["step"]
        stamped = ["/drone/pose", "/drone/velocity", "/joint_states", "/imu/data"]
        if status["step"]:
            stamped.append("/gripper/wrench")

        def synced():
            for topic in ("/contact/states", "/ground_truth/objects", "/drone/rotor_states"):
                msg = self.data.get(topic)
                if msg is None or (msg["episode_id"], msg["step"]) != frame:
                    return False
            for topic in stamped:
                if topic not in self.data:
                    return False
                t = self.data[topic].header.stamp
                if t.sec * 10**9 + t.nanosec != status["sim_time_ns"]:
                    return False
            return all(t in self.data for t in ("/arm/ee_pos_world", "/arm/ee_pos", "/task/states"))

        self._wait(synced, 5, f"telemetry at {frame}")
        # Unstamped arm/task topics can be dispatched after the stamped samples.
        for _ in range(3):
            self.executor.spin_once(timeout_sec=0.001)
        return status
