"""Body wrench command and applied six-rotor state for the simulated vehicle."""

from __future__ import annotations

import json
import math

from simulation.robot.spec import ROTOR_NAMES, THRUST_CONSTANT_RPS
from simulation.ros.contract import FRAMES, TOPICS


def body_wrench(message):
    """The six parallel rotors supply collective thrust and three body torques."""
    if message.header.frame_id != FRAMES.flight_base:
        raise ValueError(f"frame_id must be '{FRAMES.flight_base}'")
    force, torque = message.wrench.force, message.wrench.torque
    values = (force.x, force.y, force.z, torque.x, torque.y, torque.z)
    # Leave headroom for the float32 torque allocation matrix.
    if any(not math.isfinite(v) or abs(v) > 1e30 for v in values):
        raise ValueError("non-finite or out-of-range wrench")
    if force.x != 0 or force.y != 0 or force.z < 0:
        raise ValueError("use only nonnegative body Z thrust and XYZ torques")
    return values


def rotor_state(vehicle):
    """Report unsigned speed after actuator lag, and whether each target is at a limit."""
    dynamics = vehicle.dynamics
    applied = dynamics.last_applied[0].tolist()
    targets = dynamics.last_target[0].tolist()
    limit = dynamics.thrust_limit
    return {
        "control_mode": vehicle.active_controller,
        "name": ROTOR_NAMES,
        "thrust_n": applied,
        "rps": [math.sqrt(max(0.0, f) / THRUST_CONSTANT_RPS) for f in applied],
        "target_n": targets,
        "limit_n": limit,
        "saturated": [
            vehicle.active and (f <= 1e-5 or math.isclose(f, limit, rel_tol=1e-6))
            for f in targets
        ],
    }


class WrenchControl:
    def __init__(self, node, vehicle):
        from geometry_msgs.msg import WrenchStamped
        from std_msgs.msg import String

        self.node = node
        self.message_type = String
        self.publisher = node.create_publisher(String, TOPICS.rotor_states, 10)
        self.subscription = node.create_subscription(
            WrenchStamped, TOPICS.drone_command_wrench, self._command, 1
        )
        self.reset(vehicle)

    def reset(self, vehicle):
        self.vehicle = vehicle

    def configure(self, config):
        self.vehicle.configure_flight(
            config["control_mode"], config["wind_mps"], config["external_force_n"], config["battery_scale"]
        )

    def _command(self, message):
        try:
            self.vehicle.command_wrench(body_wrench(message))
        except ValueError as exc:
            self.node.get_logger().warning(f"Rejected {TOPICS.drone_command_wrench}: {exc}")

    def publish(self, stamp, episode_id, step):
        data = rotor_state(self.vehicle)
        data.update(
            sim_time_ns=stamp.sec * 1_000_000_000 + stamp.nanosec, episode_id=episode_id, step=step
        )
        self.publisher.publish(self.message_type(data=json.dumps(data, separators=(",", ":"))))
