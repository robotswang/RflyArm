#!/usr/bin/env python3
"""ROS 2 client shared by the top-level bulb-removal demonstration."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any, Callable, Iterable

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from simulation.robot.spec import (
    ACTIVE_JOINT_NAMES as ROBOT_ACTIVE_JOINT_NAMES,
    GRIPPER_MAX_ANGLE_RAD,
    GRIPPER_MIN_ANGLE_RAD,
    GRIPPER_NORMALIZED_MAX,
    GRIPPER_NORMALIZED_MIN,
    PUBLIC_GRIPPER_NAME,
    gripper_angle_rad_to_normalized,
    gripper_normalized_to_angle_rad,
)
from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, FRAMES, TOPICS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SIMULATION_LAUNCHER = PROJECT_ROOT / "run_simulation.py"
STARTUP_TIMEOUT_S = 300.0
COMMAND_TIMEOUT_S = 300.0
ACTIVE_ARM_JOINT_NAMES = ROBOT_ACTIVE_JOINT_NAMES
GRIPPER_NAME = PUBLIC_GRIPPER_NAME
# The public ``gripper`` position in both command and state JointState
# messages is normalized to [-1, 1].  This client converts feedback back to
# physical radians immediately so settling and safety checks remain expressed
# in meaningful physical units.  Velocities remain rad/s.
# Match the proven fourteenth-commit task sequencing: reaching the requested
# angle is not enough while the fingers are still moving.  Waiting for this
# speed bound prevents the following arm command from turning a closing
# transient into a contact oscillation.
GRIPPER_SPEED_LIMIT_RAD_S = 0.05
ARM_SPEED_LIMIT_RAD_S = 0.05
GRIPPER_STABLE_DURATION_S = 0.3


def _finite_float(value: Any, default: float | None = None) -> float | None:
    """Convert a JSON value to a finite float, returning ``default`` on error."""

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def _vector(value: Any, length: int) -> tuple[float, ...] | None:
    # ROS 2 generated array fields are ``array.array`` instances rather than
    # Python lists, while decoded task JSON uses lists.  Accept any finite
    # sized sequence but reject strings/bytes, which are iterable yet cannot
    # represent a numeric vector.
    if isinstance(value, (str, bytes)):
        return None
    try:
        if len(value) != length:
            return None
    except (TypeError, ValueError):
        return None
    try:
        result = tuple(_finite_float(item) for item in value)
    except TypeError:
        return None
    if any(item is None for item in result):
        return None
    return tuple(float(item) for item in result)


@dataclass(frozen=True, slots=True)
class TaskState:
    """Decoded aggregate message published on ``/task/states``."""

    takeoff_enabled: bool | None = None
    platform_locked: bool | None = None
    bulb_state: str | None = None
    progress_deg: float | None = None

    @classmethod
    def from_message(cls, message: String) -> "TaskState":
        try:
            payload = json.loads(str(message.data))
        except (TypeError, ValueError, json.JSONDecodeError):
            return cls()
        if not isinstance(payload, dict):
            return cls()
        bulb_state = payload.get("bulb_state")
        if bulb_state is not None:
            bulb_state = str(bulb_state).strip().upper() or None
        locked = payload.get("platform_locked")
        if not isinstance(locked, bool):
            locked = None
        takeoff_enabled = payload.get("takeoff_enabled")
        if not isinstance(takeoff_enabled, bool):
            takeoff_enabled = None
        return cls(
            takeoff_enabled=takeoff_enabled,
            platform_locked=locked,
            bulb_state=bulb_state,
            progress_deg=_finite_float(payload.get("progress_deg")),
        )


class RflyarmTaskClient(Node):
    """ROS 2 publisher/subscriber facade for the current simulator contract."""

    def __init__(self, node_name: str, simulator: subprocess.Popen | None = None):
        super().__init__(node_name)
        self.simulator = simulator
        self.sim_time_s: float | None = None
        self.drone_pose: PoseStamped | None = None
        self.drone_pose_sequence = 0
        self.drone_speed_mps: float = math.inf
        self._previous_drone_sample: tuple[float, tuple[float, float, float]] | None = None
        self.drone_linear_velocity: tuple[float, float, float] | None = None
        self.drone_angular_velocity: tuple[float, float, float] | None = None
        self.drone_velocity_sequence = 0
        self.joint_positions: dict[str, float] = {}
        self.joint_velocities: dict[str, float] = {}
        self.joint_sequence = 0
        self.ee_position: tuple[float, float, float, float, float] | None = None
        self.ee_sequence = 0
        self.ee_world_position: tuple[float, float, float, float, float] | None = None
        self.ee_world_sequence = 0
        self.task_state = TaskState()
        self.task_state_sequence = 0

        # Mirror of the bridge: commands queue, state feedback keeps only the
        # newest sample so a busy client never acts on a stale pose.
        command_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.command_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.state_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        sync_state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.synchronized_state_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        clock_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.clock_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.drone_publisher = self.create_publisher(
            PoseStamped, TOPICS.drone_command_pose, command_qos
        )
        self.joint_publisher = self.create_publisher(
            JointState, TOPICS.joint_command, command_qos
        )
        self.ee_publisher = self.create_publisher(
            Float64MultiArray, TOPICS.arm_command_ee_position, command_qos
        )
        self.task_publisher = self.create_publisher(
            String, TOPICS.task_command, command_qos
        )

        self.create_subscription(
            Clock, TOPICS.clock, self._clock_callback, clock_qos
        )
        self.create_subscription(
            PoseStamped, TOPICS.drone_pose, self._drone_callback, sync_state_qos
        )
        self.create_subscription(
            TwistStamped, TOPICS.drone_velocity, self._velocity_callback, sync_state_qos
        )
        self.create_subscription(
            JointState, TOPICS.joint_states, self._joint_callback, sync_state_qos
        )
        self.create_subscription(
            Float64MultiArray, TOPICS.arm_ee_position, self._ee_callback, state_qos
        )
        self.create_subscription(
            Float64MultiArray,
            TOPICS.arm_ee_world_position,
            self._ee_world_callback,
            state_qos,
        )
        self.create_subscription(
            String, TOPICS.task_state, self._task_callback, state_qos
        )

    @staticmethod
    def _stamp_seconds(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9

    def _clock_callback(self, message: Clock) -> None:
        self.sim_time_s = self._stamp_seconds(message.clock)

    def _drone_callback(self, message: PoseStamped) -> None:
        self.drone_pose = message
        self.drone_pose_sequence += 1
        stamp_s = self._stamp_seconds(message.header.stamp)
        point = (
            float(message.pose.position.x),
            float(message.pose.position.y),
            float(message.pose.position.z),
        )
        previous = self._previous_drone_sample
        if previous is not None:
            previous_time, previous_point = previous
            elapsed = stamp_s - previous_time
            if elapsed > 1.0e-9:
                self.drone_speed_mps = math.sqrt(
                    sum((current - old) ** 2 for current, old in zip(point, previous_point))
                ) / elapsed
        self._previous_drone_sample = (stamp_s, point)

    def _velocity_callback(self, message: TwistStamped) -> None:
        linear = message.twist.linear
        angular = message.twist.angular
        values = tuple(float(value) for value in (linear.x, linear.y, linear.z))
        angular_values = tuple(float(value) for value in (angular.x, angular.y, angular.z))
        if not all(math.isfinite(value) for value in (*values, *angular_values)):
            return
        self.drone_linear_velocity = values
        self.drone_angular_velocity = angular_values
        self.drone_velocity_sequence += 1

    def _joint_callback(self, message: JointState) -> None:
        positions: dict[str, float] = {}
        for name, position in zip(message.name, message.position):
            numeric = float(position)
            if not math.isfinite(numeric):
                continue
            name = str(name)
            if name == GRIPPER_NAME:
                try:
                    numeric = gripper_normalized_to_angle_rad(numeric)
                except ValueError:
                    self.get_logger().warning(
                        "Ignoring gripper feedback outside normalized range "
                        f"[{GRIPPER_NORMALIZED_MIN:.1f}, "
                        f"{GRIPPER_NORMALIZED_MAX:.1f}]: {numeric:.6f}"
                    )
                    continue
            positions[name] = numeric
        self.joint_positions = positions
        self.joint_velocities = {
            str(name): float(velocity)
            for name, velocity in zip(message.name, message.velocity)
            if math.isfinite(float(velocity))
        }
        self.joint_sequence += 1

    def _ee_callback(self, message: Float64MultiArray) -> None:
        values = _vector(message.data, 5)
        if values is not None:
            self.ee_position = values  # type: ignore[assignment]
            self.ee_sequence += 1

    def _ee_world_callback(self, message: Float64MultiArray) -> None:
        values = _vector(message.data, 5)
        if values is not None:
            self.ee_world_position = values  # type: ignore[assignment]
            self.ee_world_sequence += 1

    def _task_callback(self, message: String) -> None:
        state = TaskState.from_message(message)
        # Ignore malformed empty messages until a valid aggregate state arrives.
        if (
            state.takeoff_enabled is None
            and state.platform_locked is None
            and state.bulb_state is None
        ):
            return
        self.task_state = state
        self.task_state_sequence += 1

    def _check_simulator(self) -> None:
        if self.simulator is None:
            return
        return_code = self.simulator.poll()
        if return_code is not None:
            raise RuntimeError(
                "Isaac Sim exited before the command sequence completed: "
                f"{return_code}"
            )

    def spin_until(
        self,
        predicate: Callable[[], bool],
        label: str,
        timeout_s: float = COMMAND_TIMEOUT_S,
    ) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while rclpy.ok():
            self._check_simulator()
            if predicate():
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(f"Timed out waiting for {label}")
            rclpy.spin_once(self, timeout_sec=min(0.1, remaining))
        raise RuntimeError(f"ROS 2 stopped while waiting for {label}")

    def wait_until_ready(self) -> None:
        publishers = (
            self.drone_publisher,
            self.joint_publisher,
            self.ee_publisher,
            self.task_publisher,
        )

        def ready() -> bool:
            feedback_ready = (
                self.sim_time_s is not None
                and self.drone_pose is not None
                and bool(self.joint_positions)
                and self.ee_position is not None
            )
            return feedback_ready and self.task_state_sequence > 0 and all(
                publisher.get_subscription_count() > 0 for publisher in publishers
            )

        print("[Rflyarm] waiting for the current ROS 2 interfaces")
        self.spin_until(ready, "current ROS 2 interfaces", STARTUP_TIMEOUT_S)

    def wait_for_sim_duration(self, duration_s: float) -> None:
        if self.sim_time_s is None:
            self.spin_until(
                lambda: self.sim_time_s is not None,
                "simulation clock",
                STARTUP_TIMEOUT_S,
            )
        target = float(self.sim_time_s) + float(duration_s)
        self.spin_until(
            lambda: self.sim_time_s is not None and self.sim_time_s >= target,
            f"simulation duration {duration_s:.2f} s",
        )

    def publish_takeoff(self) -> int:
        return self.publish_task_command({"action": "takeoff"})

    def publish_drone_target(self, position: Iterable[float]) -> int:
        values = tuple(float(item) for item in position)
        if len(values) != 3 or not all(math.isfinite(item) for item in values):
            raise ValueError("drone target must contain three finite coordinates")
        message = PoseStamped()
        message.header.frame_id = FRAMES.map
        message.pose.position.x, message.pose.position.y, message.pose.position.z = values
        message.pose.orientation.w = 1.0
        previous = self.drone_pose_sequence
        self.drone_publisher.publish(message)
        return previous

    def wait_for_drone_target(
        self,
        target: Iterable[float],
        *,
        after_sequence: int = 0,
        tolerance_m: float = 0.02,
        speed_limit_mps: float = 0.03,
        require_z_at_least: float | None = None,
    ) -> None:
        desired = tuple(float(item) for item in target)
        last = (math.inf, math.inf)

        def reached() -> bool:
            nonlocal last
            if self.drone_pose is None or self.drone_pose_sequence <= after_sequence:
                return False
            actual = self.drone_pose.pose.position
            point = (
                float(actual.x),
                float(actual.y),
                float(actual.z),
            )
            error = math.sqrt(sum((a - b) ** 2 for a, b in zip(point, desired)))
            last = (error, self.drone_speed_mps)
            return (
                error <= tolerance_m
                and self.drone_speed_mps <= speed_limit_mps
                and (
                    require_z_at_least is None
                    or point[2] >= float(require_z_at_least)
                )
            )

        try:
            self.spin_until(reached, f"drone target {desired}")
        except TimeoutError as exc:
            raise TimeoutError(
                f"{exc}; position error={last[0]:.4f} m, speed={last[1]:.4f} m/s"
            ) from exc

    def publish_joint_targets(
        self,
        positions: dict[str, float],
    ) -> int:
        """Publish arm-radian targets and a normalized gripper target."""

        allowed = set(ACTIVE_ARM_JOINT_NAMES) | {GRIPPER_NAME}
        unknown = set(positions) - allowed
        if unknown:
            raise ValueError(f"unknown joint command(s): {sorted(unknown)}")
        for name, position in positions.items():
            value = float(position)
            if not math.isfinite(value):
                raise ValueError(f"target for {name} must be finite")
            if name == GRIPPER_NAME and not (
                GRIPPER_NORMALIZED_MIN <= value <= GRIPPER_NORMALIZED_MAX
            ):
                raise ValueError(
                    "normalized gripper target must be in "
                    f"[{GRIPPER_NORMALIZED_MIN:.1f}, "
                    f"{GRIPPER_NORMALIZED_MAX:.1f}], got {value:.6f}"
                )
        message = JointState()
        message.name = list(positions)
        message.position = [float(positions[name]) for name in message.name]
        previous = self.joint_sequence
        self.joint_publisher.publish(message)
        return previous

    def publish_gripper(self, normalized: float) -> int:
        """Publish a normalized gripper position on ``/joint_command``."""

        value = float(normalized)
        if (
            not math.isfinite(value)
            or not GRIPPER_NORMALIZED_MIN <= value <= GRIPPER_NORMALIZED_MAX
        ):
            raise ValueError(
                "normalized gripper target must be finite and in "
                f"[{GRIPPER_NORMALIZED_MIN:.1f}, "
                f"{GRIPPER_NORMALIZED_MAX:.1f}]"
            )
        return self.publish_joint_targets({GRIPPER_NAME: value})

    def publish_gripper_angle_rad(self, angle_rad: float) -> int:
        """Publish a physical-angle target through the normalized ROS topic.

        This is intentionally an explicit compatibility helper for internal
        callers and tests; the public ``/joint_command`` contract remains
        normalized.
        """

        return self.publish_gripper(gripper_angle_rad_to_normalized(angle_rad))

    def wait_for_gripper_angle_rad(
        self,
        target: float,
        *,
        after_sequence: int = 0,
        tolerance: float = 0.06,
        speed_limit_rad_s: float = GRIPPER_SPEED_LIMIT_RAD_S,
        arm_speed_limit_rad_s: float = ARM_SPEED_LIMIT_RAD_S,
        stable_duration_s: float = GRIPPER_STABLE_DURATION_S,
    ) -> None:
        """Internal wait helper using the physical angle in radians."""

        value = float(target)
        speed_limit = float(speed_limit_rad_s)
        arm_speed_limit = float(arm_speed_limit_rad_s)
        stable_duration = float(stable_duration_s)
        if (
            not math.isfinite(value)
            or not GRIPPER_MIN_ANGLE_RAD <= value <= GRIPPER_MAX_ANGLE_RAD
        ):
            raise ValueError(
                "gripper target must be finite and in "
                f"[{GRIPPER_MIN_ANGLE_RAD:.6f}, {GRIPPER_MAX_ANGLE_RAD:.6f}] rad"
            )
        if not math.isfinite(speed_limit) or speed_limit < 0.0:
            raise ValueError("gripper speed limit must be finite and non-negative")
        if not math.isfinite(arm_speed_limit) or arm_speed_limit < 0.0:
            raise ValueError("arm speed limit must be finite and non-negative")
        if not math.isfinite(stable_duration) or stable_duration < 0.0:
            raise ValueError("stable duration must be finite and non-negative")
        stable_since_s: float | None = None
        last_joint_sequence = after_sequence
        last = (math.inf, math.inf, math.inf, 0.0)

        def reached() -> bool:
            nonlocal last, last_joint_sequence, stable_since_s
            if (
                self.joint_sequence <= after_sequence
                or self.joint_sequence == last_joint_sequence
                or self.sim_time_s is None
                or GRIPPER_NAME not in self.joint_positions
                or GRIPPER_NAME not in self.joint_velocities
                or any(
                    name not in self.joint_velocities
                    for name in ACTIVE_ARM_JOINT_NAMES
                )
            ):
                return False
            last_joint_sequence = self.joint_sequence
            position_error = abs(self.joint_positions[GRIPPER_NAME] - value)
            gripper_speed = abs(self.joint_velocities[GRIPPER_NAME])
            arm_speed = max(
                abs(self.joint_velocities[name]) for name in ACTIVE_ARM_JOINT_NAMES
            )
            stable = (
                position_error <= tolerance
                and gripper_speed <= speed_limit
                and arm_speed <= arm_speed_limit
            )
            if stable:
                if stable_since_s is None:
                    stable_since_s = float(self.sim_time_s)
                stable_elapsed_s = max(0.0, float(self.sim_time_s) - stable_since_s)
            else:
                stable_since_s = None
                stable_elapsed_s = 0.0
            last = (position_error, gripper_speed, arm_speed, stable_elapsed_s)
            return stable and stable_elapsed_s >= stable_duration

        try:
            self.spin_until(reached, f"gripper angle {value:.3f} rad")
        except TimeoutError as exc:
            raise TimeoutError(
                f"{exc}; gripper error={last[0]:.4f} rad, "
                f"gripper speed={last[1]:.4f} rad/s, "
                f"max arm speed={last[2]:.4f} rad/s, "
                f"stable={last[3]:.3f}/{stable_duration:.3f} s"
            ) from exc

    def wait_for_gripper(
        self,
        target: float,
        *,
        after_sequence: int = 0,
        tolerance: float = 0.06,
        speed_limit_rad_s: float = GRIPPER_SPEED_LIMIT_RAD_S,
        arm_speed_limit_rad_s: float = ARM_SPEED_LIMIT_RAD_S,
        stable_duration_s: float = GRIPPER_STABLE_DURATION_S,
    ) -> None:
        """Wait for a normalized gripper target from ``/joint_command``."""

        self.wait_for_gripper_normalized(
            target,
            after_sequence=after_sequence,
            tolerance=tolerance,
            speed_limit_rad_s=speed_limit_rad_s,
            arm_speed_limit_rad_s=arm_speed_limit_rad_s,
            stable_duration_s=stable_duration_s,
        )

    def wait_for_gripper_normalized(
        self,
        target: float,
        *,
        after_sequence: int = 0,
        tolerance: float = 0.06,
        speed_limit_rad_s: float = GRIPPER_SPEED_LIMIT_RAD_S,
        arm_speed_limit_rad_s: float = ARM_SPEED_LIMIT_RAD_S,
        stable_duration_s: float = GRIPPER_STABLE_DURATION_S,
    ) -> None:
        """Wait for a normalized target while checking physical feedback."""

        normalized = float(target)
        if (
            not math.isfinite(normalized)
            or not GRIPPER_NORMALIZED_MIN <= normalized <= GRIPPER_NORMALIZED_MAX
        ):
            raise ValueError(
                "normalized gripper target must be finite and in "
                f"[{GRIPPER_NORMALIZED_MIN:.1f}, "
                f"{GRIPPER_NORMALIZED_MAX:.1f}]"
            )
        tolerance_normalized = float(tolerance)
        if not math.isfinite(tolerance_normalized) or tolerance_normalized < 0.0:
            raise ValueError("normalized gripper tolerance must be finite and non-negative")
        half_span_rad = 0.5 * (GRIPPER_MAX_ANGLE_RAD - GRIPPER_MIN_ANGLE_RAD)
        self.wait_for_gripper_angle_rad(
            gripper_normalized_to_angle_rad(normalized),
            after_sequence=after_sequence,
            tolerance=tolerance_normalized * half_span_rad,
            speed_limit_rad_s=speed_limit_rad_s,
            arm_speed_limit_rad_s=arm_speed_limit_rad_s,
            stable_duration_s=stable_duration_s,
        )

    def publish_ee_target(self, target: Iterable[float]) -> int:
        values = tuple(float(item) for item in target)
        if len(values) != 5 or not all(math.isfinite(item) for item in values):
            raise ValueError("EE target must be [x, y, z, pitch, roll] with finite values")
        message = Float64MultiArray()
        message.data = list(values)
        previous = self.ee_sequence
        self.ee_publisher.publish(message)
        return previous

    def wait_for_ee_target(
        self,
        target: Iterable[float],
        *,
        after_sequence: int = 0,
        position_tolerance_m: float = 0.02,
        angle_tolerance_rad: float = math.radians(6.0),
    ) -> None:
        desired = tuple(float(item) for item in target)
        last = (math.inf, math.inf, math.inf)

        def reached() -> bool:
            nonlocal last
            if self.ee_position is None or self.ee_sequence <= after_sequence:
                return False
            position_error = math.sqrt(
                sum((actual - expected) ** 2 for actual, expected in zip(self.ee_position[:3], desired[:3]))
            )
            angle_errors = [
                abs(math.atan2(math.sin(actual - expected), math.cos(actual - expected)))
                for actual, expected in zip(self.ee_position[3:], desired[3:])
            ]
            angle_error = max(angle_errors)
            last = (position_error, angle_error, self.ee_sequence)
            return position_error <= position_tolerance_m and angle_error <= angle_tolerance_rad

        try:
            self.spin_until(reached, f"EE target {desired}")
        except TimeoutError as exc:
            raise TimeoutError(
                f"{exc}; position error={last[0]:.4f} m, angle error={math.degrees(last[1]):.2f} deg"
            ) from exc

    def wait_for_world_ee_target(
        self,
        target: Iterable[float],
        *,
        after_sequence: int = 0,
        position_tolerance_m: float = 0.02,
        angle_tolerance_rad: float = math.radians(6.0),
    ) -> None:
        """Wait until world-frame TCP feedback reaches ``target``."""

        desired = tuple(float(item) for item in target)
        if len(desired) != 5 or not all(math.isfinite(item) for item in desired):
            raise ValueError("world EE target must contain five finite values")
        last = (math.inf, math.inf, 0)

        def reached() -> bool:
            nonlocal last
            if self.ee_world_position is None or self.ee_world_sequence <= after_sequence:
                return False
            position_error = math.sqrt(
                sum(
                    (actual - expected) ** 2
                    for actual, expected in zip(self.ee_world_position[:3], desired[:3])
                )
            )
            angle_errors = [
                abs(math.atan2(math.sin(actual - expected), math.cos(actual - expected)))
                for actual, expected in zip(self.ee_world_position[3:], desired[3:])
            ]
            angle_error = max(angle_errors)
            last = (position_error, angle_error, self.ee_world_sequence)
            return position_error <= position_tolerance_m and angle_error <= angle_tolerance_rad

        try:
            self.spin_until(reached, f"world EE target {desired}")
        except TimeoutError as exc:
            raise TimeoutError(
                f"{exc}; world position error={last[0]:.4f} m, "
                f"angle error={math.degrees(last[1]):.2f} deg"
            ) from exc

    def publish_task_command(self, payload: dict[str, Any]) -> int:
        if not isinstance(payload, dict) or not payload.get("action"):
            raise ValueError("task command must be a JSON object with an action")
        message = String()
        message.data = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        previous = self.task_state_sequence
        self.task_publisher.publish(message)
        return previous

    def publish_platform_lock(self, enabled: bool) -> int:
        return self.publish_task_command(
            {"action": "platform_lock", "enabled": bool(enabled)}
        )

    def wait_for_takeoff_enabled(self, *, after_sequence: int = 0) -> None:
        self.spin_until(
            lambda: (
                self.task_state_sequence > after_sequence
                and self.task_state.takeoff_enabled is True
            ),
            "takeoff_enabled=true",
        )

    def wait_for_platform_lock(self, expected: bool, *, after_sequence: int = 0) -> None:
        self.spin_until(
            lambda: (
                self.task_state_sequence > after_sequence
                and self.task_state.platform_locked is bool(expected)
            ),
            f"platform_locked={expected}",
        )

    def wait_for_bulb_state(
        self,
        states: str | set[str],
        *,
        after_sequence: int = 0,
    ) -> None:
        expected = (
            {str(states).upper()}
            if isinstance(states, str)
            else {str(item).upper() for item in states}
        )
        self.spin_until(
            lambda: (
                self.task_state_sequence > after_sequence
                and self.task_state.bulb_state in expected
            ),
            f"bulb state in {sorted(expected)}",
        )


def start_simulator() -> subprocess.Popen:
    """Start the fixed public launcher without obsolete command-line flags."""

    if not SIMULATION_LAUNCHER.is_file() or not os.access(SIMULATION_LAUNCHER, os.X_OK):
        raise FileNotFoundError(f"Simulation launcher not found: {SIMULATION_LAUNCHER}")
    return subprocess.Popen(
        [str(SIMULATION_LAUNCHER)],
        cwd=PROJECT_ROOT,
        start_new_session=True,
    )


def stop_simulator(simulator: subprocess.Popen | None) -> None:
    if simulator is None or simulator.poll() is not None:
        return
    try:
        os.killpg(simulator.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        simulator.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(simulator.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        simulator.wait()


__all__ = [
    "ACTIVE_ARM_JOINT_NAMES",
    "COMMAND_TIMEOUT_S",
    "GRIPPER_MAX_ANGLE_RAD",
    "GRIPPER_MIN_ANGLE_RAD",
    "GRIPPER_NAME",
    "GRIPPER_NORMALIZED_MAX",
    "GRIPPER_NORMALIZED_MIN",
    "PROJECT_ROOT",
    "RflyarmTaskClient",
    "STARTUP_TIMEOUT_S",
    "TaskState",
    "start_simulator",
    "stop_simulator",
]
