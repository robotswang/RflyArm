"""Closed-loop commands for one dedicated, localhost-only RflyArm simulation."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
import os
import threading
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.signals import SignalHandlerOptions

from rflyarm.core.robot_spec import gripper_angle_rad_to_normalized
from simulation.config import FLIGHT_TARGET_XY, TAKEOFF_ALTITUDE_M
from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, FRAMES, ROS_NODE_NAME, TOPICS
from simulation.ros.task_client import (
    GRIPPER_NAME,
    GRIPPER_SPEED_LIMIT_RAD_S,
    GRIPPER_STABLE_DURATION_S,
    RflyarmTaskClient,
)


# The console owns the task publishers and a dedicated flight brake publisher.
# Other command inputs must also be free of writers outside a project.
_PUBLISHED = (
    TOPICS.drone_command_pose,
    TOPICS.drone_command_velocity,
    TOPICS.joint_command,
    TOPICS.gripper_command,
    TOPICS.task_command,
    TOPICS.arm_command_ee_position,
)
_PASSIVE = (TOPICS.arm_command_joint_velocity,)
_FEEDBACK = (
    TOPICS.clock,
    TOPICS.drone_pose,
    TOPICS.drone_velocity,
    TOPICS.joint_states,
    TOPICS.arm_ee_position,
    TOPICS.task_state,
)
_EMPTY = dict(
    sim_time_s=None,
    position=None,
    velocity=None,
    active=False,
    locked=False,
    mode="",
    gripper=None,
    ee=None,
)
_ACTIONS = {
    "takeoff": "起飞",
    "move_to": "飞往目标点",
    "hold": "空中悬停",
    "wait": "地面等待",
    "gripper": "调节夹爪",
}
_STALE_S = 2.5


def _exclusive(node, *, project=False) -> bool:
    def only(endpoints, expected):
        return (
            len(endpoints) == 1
            and endpoints[0].node_name == expected
            and endpoints[0].node_namespace == "/"
        )

    for topic in _PUBLISHED + _PASSIVE:
        if not only(node.get_subscriptions_info_by_topic(topic), ROS_NODE_NAME):
            return False
        # A project owns the command side while the console only observes feedback.
        if project:
            continue
        writers = node.get_publishers_info_by_topic(topic)
        if topic in _PUBLISHED:
            if not only(writers, node.get_name()):
                return False
        elif writers:
            return False
    return all(only(node.get_publishers_info_by_topic(topic), ROS_NODE_NAME) for topic in _FEEDBACK)


class _Client(RflyarmTaskClient):
    mode = ""

    def __init__(self, node_name):
        super().__init__(node_name)
        self._brake = self.create_publisher(
            TwistStamped, TOPICS.drone_command_velocity,
            DEFAULT_PUBLISH_CONFIG.velocity_command_queue_depth,
        )

    def publish_brake(self):
        message = TwistStamped()
        message.header.frame_id = FRAMES.map
        self._brake.publish(message)

    def _task_callback(self, message):
        previous = self.task_state_sequence
        super()._task_callback(message)
        if previous != self.task_state_sequence:
            self.mode = str(json.loads(message.data).get("flight_control_mode", ""))

    def sequences(self):
        return (
            self.drone_pose_sequence,
            self.drone_velocity_sequence,
            self.joint_sequence,
            self.ee_sequence,
            self.task_state_sequence,
        )

    def read_feedback(self):
        task = self.task_state
        p = self.drone_pose.pose.position
        position = [p.x, p.y, p.z]
        if (
            not all(map(math.isfinite, position))
            or task.takeoff_enabled is None
            or task.platform_locked is None
            or GRIPPER_NAME not in self.joint_positions
            or GRIPPER_NAME not in self.joint_velocities
        ):
            raise RuntimeError("收到无效的仿真反馈")
        return dict(
            sim_time_s=self.sim_time_s,
            position=position,
            velocity=list(self.drone_linear_velocity),
            active=task.takeoff_enabled,
            locked=task.platform_locked,
            mode=self.mode,
            gripper=gripper_angle_rad_to_normalized(self.joint_positions[GRIPPER_NAME]),
            gripper_speed_rad_s=self.joint_velocities[GRIPPER_NAME],
            ee=list(self.ee_position),
        )


def _check_hold_mode(action, state):
    if action == "hold" and (not state["active"] or state["locked"] or state["mode"] != "position"):
        raise RuntimeError("空中悬停需要解锁并保持位置控制")
    if action == "wait" and (state["active"] or not state["locked"]):
        raise RuntimeError("地面等待需要平台保持初始锁定状态")


def _settled(step, state, origin):
    action = step["action"]
    if action == "gripper":
        return (
            abs(state["gripper"] - step["value"]) <= 0.06
            and abs(state["gripper_speed_rad_s"]) <= GRIPPER_SPEED_LIMIT_RAD_S
        )
    if action in ("hold", "wait"):
        _check_hold_mode(action, state)
        return (
            math.dist(origin["position"], state["position"]) <= 0.08
            and math.hypot(*state["velocity"]) <= 0.05
        )
    target = (
        (*FLIGHT_TARGET_XY, TAKEOFF_ALTITUDE_M)
        if action == "takeoff"
        else (step["x"], step["y"], step["z"])
    )
    return (
        state["active"]
        and not state["locked"]
        and state["mode"] == "position"
        and math.dist(target, state["position"]) <= 0.02
        and math.hypot(*state["velocity"]) <= 0.03
    )


class Controller:
    """Use only in the ROS process dedicated to the agent's own simulator."""

    def __init__(self):
        domain = os.getenv("ROS_DOMAIN_ID", "")
        if os.getenv("ROS_LOCALHOST_ONLY") != "1" or not domain.isdecimal() or int(domain) == 0:
            raise RuntimeError("请使用独立的本机 ROS 2 域")
        if rclpy.ok():
            raise RuntimeError("当前进程已有 ROS 2 上下文")
        self._stop = threading.Event()
        self._gate = threading.RLock()
        self._running = threading.Lock()
        self._project = False
        self._state = _EMPTY
        self._last_wall = -math.inf
        self._connected = False
        self._fault = ""
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        try:
            self._node = _Client("rflyarm_agent")
            # Allow DDS discovery to see an existing graph before launching Kit.
            time.sleep(1.0)
            if self._node.get_node_names() != [self._node.get_name()]:
                raise RuntimeError("当前 ROS 2 域已被占用，请使用其他域")
            self._thread = threading.Thread(target=self._spin, daemon=True, name="rflyarm-feedback")
            self._thread.start()
        except BaseException:
            if hasattr(self, "_node"):
                self._node.destroy_node()
            rclpy.shutdown(uninstall_handlers=False)
            raise

    def close(self):
        with self._gate:
            if self._stop.is_set():
                return
            self._stop.set()
        self._thread.join()
        self._node.destroy_node()
        rclpy.shutdown(uninstall_handlers=False)

    def _spin(self):
        node = self._node
        seen = node.sequences()
        check_at = 0.0
        try:
            while not self._stop.is_set():
                rclpy.spin_once(node, timeout_sec=0.05)
                now = time.monotonic()
                if now >= check_at:
                    self._connected = _exclusive(node, project=self._project)
                    check_at = now + 0.25
                # A ticking /clock alone does not mean all feedback is fresh.
                current = node.sequences()
                if node.sim_time_s is None or not all(a > b for a, b in zip(current, seen)):
                    continue
                previous = self._state["sim_time_s"]
                if previous is not None and node.sim_time_s <= previous:
                    continue
                seen = current
                with self._gate:
                    self._state = node.read_feedback()
                    self._last_wall = now
        except Exception as exc:
            self._fault = f"ROS 2 反馈中断：{exc}"

    def set_project_control(self, active):
        with self._gate:
            if active:
                if not _exclusive(self._node) or not self._running.acquire(blocking=False):
                    raise RuntimeError("控制端点被占用，无法运行项目")
                self._project = True
            elif self._project:
                self._project = False
                self._running.release()
                self._connected = _exclusive(self._node)

    def request_project_brake(self):
        """Start braking without waiting for the project's shutdown handlers."""
        with self._gate:
            state = self.snapshot()
            if (self._project and state["ready"] and state["active"] and not state["locked"]
                    and _exclusive(self._node, project=True)):
                self._node.publish_brake()

    def brake_project(self, shutdown, log):
        """Cancel the last flight target after the project process has exited."""
        deadline = time.monotonic() + 30
        stable_since = None
        next_check = 0.0
        last = None
        while not shutdown.is_set():
            now = time.monotonic()
            if now >= deadline:
                raise RuntimeError("未能确认飞行平台已悬停并交还控制权")
            state = self._checked(shutdown)
            if state["locked"] or not state["active"]:
                log("飞行平台已锁定或未起飞，无需制动")
                return
            stamp = state["sim_time_s"]
            if last is None:
                log("项目进程已退出，正在制动并等待悬停")
            if now >= next_check:
                # DDS can still report the terminated project's publishers.
                # Brake immediately, then require exclusive ownership on return.
                if not self._project or not _exclusive(self._node, project=True):
                    raise RuntimeError("无法确认仿真控制端点")
                self._node.publish_brake()
                next_check = now + 0.25
            if last is not None and stamp > last:
                if state["mode"] != "position" or math.hypot(*state["velocity"]) > 0.05:
                    stable_since = None
                elif stable_since is None:
                    stable_since = stamp
                elif stamp - stable_since >= 0.2 and _exclusive(self._node):
                    log("已确认悬停，飞行平台恢复位置控制")
                    return
            last = stamp
            shutdown.wait(0.02)

    def snapshot(self) -> dict:
        with self._gate:
            fresh = time.monotonic() - self._last_wall <= _STALE_S
            ready = fresh and self._connected and not self._fault and not self._stop.is_set()
            return dict(self._state, ready=ready)

    def _checked(self, cancel):
        if cancel.is_set() or self._stop.is_set():
            raise RuntimeError("实验已停止")
        state = self.snapshot()
        if not state["ready"]:
            raise RuntimeError(self._fault or "仿真反馈超时或 ROS 2 端点不独占")
        return state

    def _publish(self, step, cancel):
        with self._gate:
            state = self._checked(cancel)
            if not _exclusive(self._node):
                raise RuntimeError("ROS 2 控制端点冲突")
            action = step["action"]
            if action == "takeoff":
                if state["active"] or not state["locked"]:
                    raise RuntimeError("当前状态无法起飞")
                self._node.publish_takeoff()
            elif action == "move_to":
                if not state["active"] or state["locked"]:
                    raise RuntimeError("请先完成起飞")
                self._node.publish_drone_target((step["x"], step["y"], step["z"]))
            elif action == "gripper":
                self._node.publish_gripper(step["value"])
            elif action in ("hold", "wait"):
                _check_hold_mode(action, state)
            else:
                raise RuntimeError("未支持的实验动作")
            return state

    def execute(
        self, steps: list[dict], cancel: threading.Event, log: Callable[[str], None]
    ) -> dict:
        from rflyarm.agent.plan import validate_steps

        if not self._running.acquire(blocking=False):
            raise RuntimeError("已有实验正在运行")
        try:
            state = self._checked(cancel)
            try:
                plan = validate_steps(steps, active=state["active"])
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
            start = state["sim_time_s"]
            initial_position = state["position"]
            peak_z = state["position"][2]
            peak_speed = math.hypot(*state["velocity"])
            for i, step in enumerate(plan, 1):
                action = step["action"]
                log(f"{i}/{len(plan)}  {_ACTIONS[action]}")
                origin = self._publish(step, cancel)
                duration = step.get(
                    "seconds", GRIPPER_STABLE_DURATION_S if action == "gripper" else 0.2
                )
                stable_since = (
                    origin["sim_time_s"]
                    if action in ("wait", "hold") and _settled(step, origin, origin)
                    else None
                )
                deadline = time.monotonic() + max(300.0, duration * 30.0)
                last = origin["sim_time_s"]
                while True:
                    cancel.wait(0.02)
                    state = self._checked(cancel)
                    now = state["sim_time_s"]
                    if time.monotonic() >= deadline or now - origin["sim_time_s"] > duration + 20:
                        raise RuntimeError(f"{_ACTIONS[action]}超时，未达到稳定条件")
                    if now <= last:
                        continue
                    last = now
                    peak_z = max(peak_z, state["position"][2])
                    peak_speed = max(peak_speed, math.hypot(*state["velocity"]))
                    if not _settled(step, state, origin):
                        stable_since = None
                    elif stable_since is None:
                        stable_since = now
                    elif now - stable_since >= duration:
                        break
                log(f"{_ACTIONS[action]}完成，仿真时间 {now:.2f} s")
            return dict(
                steps=len(plan),
                plan=plan,
                initial_position=initial_position,
                duration_s=now - start,
                max_altitude_m=peak_z,
                max_speed_mps=peak_speed,
                final_position=state["position"],
                final_gripper=state["gripper"],
            )
        finally:
            self._running.release()
