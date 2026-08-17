#!/usr/bin/env python3
"""Run the flight ceiling-bulb removal demonstration.

With no arguments, the script runs the complete takeoff, ceiling-contact,
removal, unlock and landing sequence.  ``--fixed`` starts the simulator with
the platform already fixed at the ceiling and sends no control commands.
``--fixed-remove`` starts from the same fixed platform pose and performs the
prescribed Cartesian removal sequence, then stops issuing commands without
waiting for the physical bulb state or unlocking the platform.  ``--fixed-remove-once``
follows the same initial fixed-platform path but stops after the first
rotation.  After every mode, the client remains attached to the running
simulator without issuing commands.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys


ROS_SETUP = Path("/opt/ros/humble/setup.bash")
ROS_PYTHON = Path("/usr/bin/python3")
BOOTSTRAP_MARKER = "RFLYARM_REMOVE_BULB_ROS_BOOTSTRAPPED"
FIXED_PLATFORM_ENV = "RFLYARM_REMOVE_BULB_FIXED_PLATFORM"
FIXED_ARGUMENT = "--fixed"
FIXED_REMOVE_ARGUMENT = "--fixed-remove"
FIXED_REMOVE_ONCE_ARGUMENT = "--fixed-remove-once"


def _bootstrap_ros() -> None:
    """Re-exec through the system ROS 2 environment when needed."""

    if os.environ.get(BOOTSTRAP_MARKER) == "1":
        return
    if not ROS_SETUP.is_file():
        raise FileNotFoundError(f"ROS 2 Humble setup not found: {ROS_SETUP}")
    if not ROS_PYTHON.is_file():
        raise FileNotFoundError(f"System Python not found: {ROS_PYTHON}")
    environment = os.environ.copy()
    for name in (
        "PYTHONPATH",
        "ROS_DISTRO",
        "AMENT_PREFIX_PATH",
        "COLCON_PREFIX_PATH",
        "RMW_IMPLEMENTATION",
        "LD_LIBRARY_PATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
    ):
        environment.pop(name, None)
    environment[BOOTSTRAP_MARKER] = "1"
    command = [
        "/usr/bin/bash",
        "-c",
        'set -e; source "$1"; shift; exec "$@"',
        "remove_bulb.py",
        str(ROS_SETUP),
        str(ROS_PYTHON),
        str(Path(__file__).resolve()),
        *sys.argv[1:],
    ]
    os.execve(command[0], command, environment)


_bootstrap_ros()

import rclpy

from simulation.ros.task_client import (
    RflyarmTaskClient,
    start_simulator,
    stop_simulator,
)
from simulation.robot.spec import (
    GRIPPER_MAX_ANGLE_RAD,
    GRIPPER_NORMALIZED_MAX,
    GRIPPER_NORMALIZED_MIN,
)


LANDING_TARGET = (0.0, 0.0, 1.0)
PLATFORM_PRECONTACT_TARGET = (0.06, -0.2, 7.74)
PLATFORM_TARGET = (0.06, -0.2, 7.8)
FIXED_PLATFORM_POSITION = (0.06, -0.2, 7.751665)
FIXED_PLATFORM_ORIENTATION_XYZW = (0.0, 0.0, 0.0, 1.0)
FIXED_PLATFORM_POSITION_TOLERANCE_M = 1.0e-4
FIXED_PLATFORM_QUATERNION_TOLERANCE = 1.0e-5
TAKEOFF_MIN_Z_M = 0.90
CEILING_CONTACT_MIN_Z_M = 7.751
PLATFORM_POSITION_TOLERANCE_M = 0.01
PLATFORM_SPEED_LIMIT_M_S = 0.01
PLATFORM_CONTACT_STABLE_DURATION_S = 0.20
ARM_PREGRASP_TARGET = (0.0, 0.2, 0.55, 1.57, 1.57)
ARM_GRASP_TARGET = (0.0, 0.2, 0.563, 1.57, 1.57)
ARM_ROTATION_START_TARGET = (0.0, 0.2, 0.563, 0.95, 1.57)
ARM_ROTATION_END_TARGET = ARM_GRASP_TARGET
ARM_ROTATION_POSITION = ARM_ROTATION_END_TARGET[:3]
ARM_POSITION_TOLERANCE_M = 0.010
ARM_ANGLE_TOLERANCE_RAD = 0.03
ARM_LINEAR_SPEED_LIMIT_M_S = 0.002
ARM_ANGULAR_SPEED_LIMIT_RAD_S = 0.02
ARM_STABLE_DURATION_S = 0.20
# The ROS command/state position is normalized, while the safety thresholds
# below remain physical because torque and velocity checks are physical.
GRIPPER_CLOSED_ANGLE_MAX_RAD = -0.40
GRIPPER_CONTACT_TORQUE_N_M = 3.6
GRIPPER_CLOSE_SPEED_LIMIT_RAD_S = 0.02
GRIPPER_CLOSE_STABLE_DURATION_S = 0.30
GRIPPER_OPEN_ANGLE_TOLERANCE_RAD = 0.05
GRIPPER_OPEN_SPEED_LIMIT_RAD_S = 0.01
GRIPPER_OPEN_STABLE_DURATION_S = 0.20
REMOVAL_TWIST_CYCLES = 5


# 流程切换条件表（误差和速度均使用反馈值）：
#
# | 阶段/动作 | 条件项 | 阈值及连续时间 |
# | --- | --- | --- |
# | 起飞 | takeoff_enabled、高度 | true 且 z >= 0.90 m；无需连续计时 |
# | 平台预接触 | 三维位置误差模、三维速度模 | < 0.01 m、< 0.01 m/s；无需连续计时 |
# | 接触天花板 | 三维速度模、高度 | < 0.01 m/s 且 z >= 7.751 m；全部连续 0.20 s |
# | 锁定平台 | platform_locked | true；无需连续计时 |
# | ArmReady | TCP 三维位置误差模 | < 0.010 m（全部连续 0.20 s） |
# | ArmReady | pitch/roll 最大包角误差 | < 0.03 rad（全部连续 0.20 s） |
# | ArmReady | TCP 三维线速度模 | < 0.002 m/s（全部连续 0.20 s） |
# | ArmReady | pitch/roll 姿态速度模 | < 0.02 rad/s（全部连续 0.20 s） |
# | 夹爪关闭 | normalized gripper <= -0.763944（对应 -0.40 rad）或 abs(gripper_torque) >= 3.6 N*m | 全部连续 0.30 s |
# | 夹爪关闭 | 物理角速度绝对值 < 0.02 rad/s | 全部连续 0.30 s |
# | 夹爪打开 | normalized gripper 接近 +1（物理角度误差 < 0.05 rad） | 全部连续 0.20 s |
# | 夹爪打开 | 物理角速度绝对值 < 0.01 rad/s | 全部连续 0.20 s |
# | 五次旋转完成 | 无参数模式：bulb_state | UNLOCKED；无需连续计时 |
# | 固定待机 | --fixed 模式 | 确认初始固定状态后不发送任何控制指令 |
# | 五次旋转完成 | --fixed-remove 模式 | 规定次数完成后立即停止上层流程 |
# | 一次旋转完成 | --fixed-remove-once 模式 | 旋转 1 次后立即停止上层流程 |
# | 解锁平台 | platform_locked | false；无需连续计时 |
# | 降落 | 三维位置误差模、三维速度模 | <= 0.04 m、<= 0.08 m/s；无需连续计时 |
#
# 连续时间使用 /clock 的仿真时间；任意一帧不满足全部条件即清零重计。


def _wrapped_angle_delta(current: float, previous: float) -> float:
    """Return ``current - previous`` wrapped to [-pi, pi]."""

    return math.atan2(math.sin(current - previous), math.cos(current - previous))


class BulbRemovalDemo(RflyarmTaskClient):
    """Publish and verify the current ROS 2 bulb-removal sequence."""

    def __init__(self, simulator=None) -> None:
        self._monitored_position: tuple[float, float, float] | None = None
        self.maximum_position_deviation_m = 0.0
        self.position_deviation_samples = 0
        self.tcp_linear_speed_m_s = math.inf
        self.tcp_angular_speed_rad_s = math.inf
        self._previous_tcp_sample = None
        self.gripper_angle_speed_rad_s = math.inf
        self._previous_gripper_sample = None
        self.joint_efforts: dict[str, float] = {}
        self.rotation_transmission_samples: list[tuple[float, float, float]] = []
        super().__init__("rflyarm_remove_bulb", simulator=simulator)

    def _joint_callback(self, message) -> None:
        """Track physical gripper-angle speed and actuator effort."""

        super()._joint_callback(message)
        self.joint_efforts = {
            str(name): float(effort)
            for name, effort in zip(message.name, message.effort)
            if math.isfinite(float(effort))
        }
        if "gripper" not in self.joint_positions:
            return
        stamp_s = self._stamp_seconds(message.header.stamp)
        angle = float(self.joint_positions["gripper"])
        previous = self._previous_gripper_sample
        if previous is not None:
            previous_time, previous_angle = previous
            elapsed = stamp_s - previous_time
            if elapsed > 1.0e-9:
                self.gripper_angle_speed_rad_s = (angle - previous_angle) / elapsed
        self._previous_gripper_sample = (stamp_s, angle)

    def _ee_callback(self, message) -> None:
        """Track TCP twist and translation error during orientation strokes."""

        super()._ee_callback(message)
        if self.sim_time_s is not None and self.ee_position is not None:
            pose = tuple(float(value) for value in self.ee_position)
            previous = self._previous_tcp_sample
            if previous is not None:
                previous_time, previous_pose = previous
                elapsed = float(self.sim_time_s) - previous_time
                if elapsed > 1.0e-9:
                    self.tcp_linear_speed_m_s = math.sqrt(
                        sum(
                            ((current - old) / elapsed) ** 2
                            for current, old in zip(pose[:3], previous_pose[:3])
                        )
                    )
                    angular_rates = (
                        _wrapped_angle_delta(current, old) / elapsed
                        for current, old in zip(pose[3:], previous_pose[3:])
                    )
                    self.tcp_angular_speed_rad_s = math.sqrt(
                        sum(rate * rate for rate in angular_rates)
                    )
                else:
                    # Do not let a duplicate-clock EE frame reuse an older,
                    # apparently settled velocity sample.
                    self.tcp_linear_speed_m_s = math.inf
                    self.tcp_angular_speed_rad_s = math.inf
            self._previous_tcp_sample = (float(self.sim_time_s), pose)
        if self._monitored_position is None or self.ee_position is None:
            return
        deviation = math.sqrt(
            sum(
                (actual - expected) ** 2
                for actual, expected in zip(
                    self.ee_position[:3], self._monitored_position
                )
            )
        )
        self.maximum_position_deviation_m = max(
            self.maximum_position_deviation_m,
            deviation,
        )
        self.position_deviation_samples += 1

    def _move_ee(self, target: tuple[float, ...], label: str) -> None:
        sequence = self.publish_ee_target(target)
        print(f"[Rflyarm] moving TCP: {label} -> {target}")
        self._wait_for_arm_ready(target, after_sequence=sequence, label=label)

    def _wait_for_takeoff_height(self, *, after_sequence: int) -> None:
        last_z = -math.inf

        def reached() -> bool:
            nonlocal last_z
            if self.drone_pose is None or self.drone_pose_sequence <= after_sequence:
                return False
            last_z = float(self.drone_pose.pose.position.z)
            return last_z >= TAKEOFF_MIN_Z_M

        try:
            self.spin_until(reached, f"takeoff height z>={TAKEOFF_MIN_Z_M:.3f} m")
        except TimeoutError as exc:
            raise TimeoutError(f"{exc}; current z={last_z:.4f} m") from exc

    def _wait_for_platform_target(
        self,
        target: tuple[float, float, float],
        *,
        after_sequence: int,
        minimum_z_m: float | None = None,
        stable_duration_s: float = 0.0,
        require_position_tolerance: bool = True,
    ) -> None:
        stable_since_s: float | None = None
        last_drone_sequence = after_sequence
        last_error = math.inf
        last_speed = math.inf
        last_z = -math.inf
        last_stable_elapsed_s = 0.0

        def reached() -> bool:
            nonlocal stable_since_s, last_drone_sequence
            nonlocal last_error, last_speed, last_z, last_stable_elapsed_s
            if (
                self.drone_pose is None
                or self.drone_pose_sequence <= after_sequence
                or self.drone_pose_sequence == last_drone_sequence
                or (stable_duration_s > 0.0 and self.sim_time_s is None)
            ):
                return False
            last_drone_sequence = self.drone_pose_sequence
            point = (
                float(self.drone_pose.pose.position.x),
                float(self.drone_pose.pose.position.y),
                float(self.drone_pose.pose.position.z),
            )
            last_error = math.sqrt(
                sum((actual - desired) ** 2 for actual, desired in zip(point, target))
            )
            last_speed = float(self.drone_speed_mps)
            last_z = point[2]
            stable = (
                (
                    not require_position_tolerance
                    or last_error < PLATFORM_POSITION_TOLERANCE_M
                )
                and last_speed < PLATFORM_SPEED_LIMIT_M_S
                and (minimum_z_m is None or last_z >= minimum_z_m)
            )
            if stable_duration_s <= 0.0:
                return stable
            now_s = float(self.sim_time_s)
            if stable:
                if stable_since_s is None:
                    stable_since_s = now_s
                last_stable_elapsed_s = max(0.0, now_s - stable_since_s)
            else:
                stable_since_s = None
                last_stable_elapsed_s = 0.0
            return stable and last_stable_elapsed_s >= stable_duration_s

        try:
            self.spin_until(reached, f"platform target {target}")
        except TimeoutError as exc:
            raise TimeoutError(
                f"{exc}; position error={last_error:.4f} m, "
                f"speed={last_speed:.4f} m/s, z={last_z:.4f} m, "
                f"stable={last_stable_elapsed_s:.3f}/{stable_duration_s:.3f} s"
            ) from exc

    def _verify_fixed_platform(self) -> None:
        """Verify the fixed pose already received by ``wait_until_ready``."""

        if self.drone_pose is None:
            raise RuntimeError("Fixed platform pose feedback is unavailable")
        pose = self.drone_pose.pose
        position = (pose.position.x, pose.position.y, pose.position.z)
        quaternion = (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        position_error = math.dist(position, FIXED_PLATFORM_POSITION)
        quaternion_error = min(
            math.dist(quaternion, FIXED_PLATFORM_ORIENTATION_XYZW),
            math.dist(
                quaternion,
                tuple(-value for value in FIXED_PLATFORM_ORIENTATION_XYZW),
            ),
        )
        if (
            position_error > FIXED_PLATFORM_POSITION_TOLERANCE_M
            or quaternion_error > FIXED_PLATFORM_QUATERNION_TOLERANCE
            or self.task_state.platform_locked is not True
        ):
            raise RuntimeError(
                "Fixed platform did not start at the requested pose: "
                f"position_error={position_error:.6f} m, "
                f"quaternion_error={quaternion_error:.6f}, "
                f"platform_locked={self.task_state.platform_locked}"
            )
        print(
            "[Rflyarm] fixed platform initial state confirmed: "
            f"position={FIXED_PLATFORM_POSITION}, "
            f"orientation_xyzw={FIXED_PLATFORM_ORIENTATION_XYZW}"
        )

    def _wait_for_arm_ready(
        self,
        target: tuple[float, ...],
        *,
        after_sequence: int,
        label: str,
    ) -> None:
        stable_since_s: float | None = None
        last_ee_sequence = after_sequence
        last = (math.inf, math.inf, math.inf, math.inf, 0.0)

        def reached() -> bool:
            nonlocal stable_since_s, last_ee_sequence, last
            if (
                self.ee_position is None
                or self.sim_time_s is None
                or self.ee_sequence <= after_sequence
                or self.ee_sequence == last_ee_sequence
            ):
                return False
            last_ee_sequence = self.ee_sequence
            position_error = math.sqrt(
                sum(
                    (actual - desired) ** 2
                    for actual, desired in zip(self.ee_position[:3], target[:3])
                )
            )
            angle_error = max(
                abs(_wrapped_angle_delta(actual, desired))
                for actual, desired in zip(self.ee_position[3:], target[3:])
            )
            stable = (
                position_error < ARM_POSITION_TOLERANCE_M
                and angle_error < ARM_ANGLE_TOLERANCE_RAD
                and self.tcp_linear_speed_m_s < ARM_LINEAR_SPEED_LIMIT_M_S
                and self.tcp_angular_speed_rad_s < ARM_ANGULAR_SPEED_LIMIT_RAD_S
            )
            now_s = float(self.sim_time_s)
            if stable:
                if stable_since_s is None:
                    stable_since_s = now_s
                stable_elapsed_s = max(0.0, now_s - stable_since_s)
            else:
                stable_since_s = None
                stable_elapsed_s = 0.0
            last = (
                position_error,
                angle_error,
                self.tcp_linear_speed_m_s,
                self.tcp_angular_speed_rad_s,
                stable_elapsed_s,
            )
            return stable and stable_elapsed_s >= ARM_STABLE_DURATION_S

        try:
            self.spin_until(reached, f"ArmReady after {label}")
        except TimeoutError as exc:
            raise TimeoutError(
                f"{exc}; position error={last[0]:.5f} m, "
                f"angle error={last[1]:.5f} rad, "
                f"linear speed={last[2]:.5f} m/s, "
                f"angular speed={last[3]:.5f} rad/s, "
                f"stable={last[4]:.3f}/{ARM_STABLE_DURATION_S:.3f} s"
            ) from exc

    def _wait_for_gripper_close(self, *, after_sequence: int, label: str) -> None:
        stable_since_s: float | None = None
        last_joint_sequence = after_sequence
        last = (math.inf, 0.0, math.inf, 0.0)

        def reached() -> bool:
            nonlocal stable_since_s, last_joint_sequence, last
            if (
                self.sim_time_s is None
                or self.joint_sequence <= after_sequence
                or self.joint_sequence == last_joint_sequence
            ):
                return False
            last_joint_sequence = self.joint_sequence
            if (
                "gripper" not in self.joint_positions
                or "gripper" not in self.joint_efforts
            ):
                stable_since_s = None
                return False
            angle = float(self.joint_positions["gripper"])
            torque = abs(float(self.joint_efforts["gripper"]))
            angle_speed = abs(float(self.gripper_angle_speed_rad_s))
            stable = (
                (
                    angle <= GRIPPER_CLOSED_ANGLE_MAX_RAD
                    or torque >= GRIPPER_CONTACT_TORQUE_N_M
                )
                and angle_speed < GRIPPER_CLOSE_SPEED_LIMIT_RAD_S
            )
            now_s = float(self.sim_time_s)
            if stable:
                if stable_since_s is None:
                    stable_since_s = now_s
                stable_elapsed_s = max(0.0, now_s - stable_since_s)
            else:
                stable_since_s = None
                stable_elapsed_s = 0.0
            last = (angle, torque, angle_speed, stable_elapsed_s)
            return stable and stable_elapsed_s >= GRIPPER_CLOSE_STABLE_DURATION_S

        try:
            self.spin_until(reached, f"gripper close ready after {label}")
        except TimeoutError as exc:
            raise TimeoutError(
                f"{exc}; angle={last[0]:.4f} rad, torque={last[1]:.4f} N*m, "
                f"angle speed={last[2]:.5f} rad/s, "
                f"stable={last[3]:.3f}/{GRIPPER_CLOSE_STABLE_DURATION_S:.3f} s"
            ) from exc

    def _wait_for_gripper_open(self, *, after_sequence: int, label: str) -> None:
        stable_since_s: float | None = None
        last_joint_sequence = after_sequence
        last = (math.inf, math.inf, 0.0)

        def reached() -> bool:
            nonlocal stable_since_s, last_joint_sequence, last
            if (
                self.sim_time_s is None
                or self.joint_sequence <= after_sequence
                or self.joint_sequence == last_joint_sequence
            ):
                return False
            last_joint_sequence = self.joint_sequence
            if "gripper" not in self.joint_positions:
                stable_since_s = None
                return False
            position_error = abs(
                float(self.joint_positions["gripper"]) - GRIPPER_MAX_ANGLE_RAD
            )
            angle_speed = abs(float(self.gripper_angle_speed_rad_s))
            stable = (
                position_error < GRIPPER_OPEN_ANGLE_TOLERANCE_RAD
                and angle_speed < GRIPPER_OPEN_SPEED_LIMIT_RAD_S
            )
            now_s = float(self.sim_time_s)
            if stable:
                if stable_since_s is None:
                    stable_since_s = now_s
                stable_elapsed_s = max(0.0, now_s - stable_since_s)
            else:
                stable_since_s = None
                stable_elapsed_s = 0.0
            last = (position_error, angle_speed, stable_elapsed_s)
            return stable and stable_elapsed_s >= GRIPPER_OPEN_STABLE_DURATION_S

        try:
            self.spin_until(reached, f"gripper open ready after {label}")
        except TimeoutError as exc:
            raise TimeoutError(
                f"{exc}; angle error={last[0]:.4f} rad, "
                f"angle speed={last[1]:.5f} rad/s, "
                f"stable={last[2]:.3f}/{GRIPPER_OPEN_STABLE_DURATION_S:.3f} s"
            ) from exc

    def _start_position_deviation_monitor(self) -> None:
        self._monitored_position = tuple(float(value) for value in ARM_ROTATION_POSITION)
        self.maximum_position_deviation_m = 0.0
        self.position_deviation_samples = 0

    def _stop_position_deviation_monitor(self) -> float:
        self._monitored_position = None
        print(
            "[Rflyarm] rotation Cartesian-position maximum deviation: "
            f"{self.maximum_position_deviation_m:.9f} m "
            f"({self.maximum_position_deviation_m * 1000.0:.6f} mm), "
            f"samples={self.position_deviation_samples}; theoretical command-path "
            "deviation=0.000000000 m"
        )
        return self.maximum_position_deviation_m

    def _sample_rotation_state(self, label: str) -> tuple[float, float]:
        """Sample measured TCP pitch and the bulb's tracked screw angle.

        The bulb term is ``progress_deg``, which the simulator already
        accumulates from the same socket-relative twist this used to recompute
        from two quaternions: ``progress_deg == 180 + twist_deg``, so every
        increment matches in sign and magnitude and the transmission ratio is
        unchanged.  Taking the scalar keeps two bulb poses off ``/task/states``.
        """

        previous_ee_sequence = self.ee_sequence
        previous_task_sequence = self.task_state_sequence
        self.spin_until(
            lambda: (
                self.ee_sequence > previous_ee_sequence
                and self.task_state_sequence > previous_task_sequence
                and self.ee_position is not None
                and self.task_state.progress_deg is not None
            ),
            f"fresh rotation state after {label}",
        )
        progress_deg = self.task_state.progress_deg
        assert self.ee_position is not None
        assert progress_deg is not None
        return (float(self.ee_position[3]), float(progress_deg))

    @staticmethod
    def _angle_delta_degrees(
        current: tuple[float, float],
        previous: tuple[float, float],
    ) -> tuple[float, float]:
        """Return signed TCP-pitch and bulb-angle increments in degrees.

        TCP pitch is a wrapped orientation, so its increment needs the
        ``[-pi, pi]`` wrap.  The bulb angle arrives already accumulated and in
        degrees, so it takes a plain difference.
        """

        return (
            math.degrees(_wrapped_angle_delta(current[0], previous[0])),
            current[1] - previous[1],
        )

    def _report_rotation_transmission(
        self,
        cycle: int,
        opened: tuple[float, float],
        start: tuple[float, float],
        closed: tuple[float, float],
        end: tuple[float, float],
    ) -> None:
        """Report one open-to-start, close, and active rotation sequence."""

        reset_tcp_deg, reset_bulb_deg = self._angle_delta_degrees(start, opened)
        close_tcp_deg, close_bulb_deg = self._angle_delta_degrees(closed, start)
        stroke_tcp_deg, stroke_bulb_deg = self._angle_delta_degrees(end, closed)
        input_angle_deg = abs(stroke_tcp_deg)
        output_angle_deg = abs(stroke_bulb_deg)
        transmission = (
            output_angle_deg / input_angle_deg
            if input_angle_deg > 1.0e-6
            else math.nan
        )
        self.rotation_transmission_samples.append(
            (input_angle_deg, output_angle_deg, transmission)
        )
        print(
            "[Rflyarm] physical rotation transmission "
            f"{cycle}: TCP={input_angle_deg:.3f} deg, "
            f"bulb={output_angle_deg:.3f} deg, ratio={transmission:.4f}"
        )
        print(
            "[Rflyarm] non-driving bulb increments "
            f"{cycle}: open-to-start={reset_bulb_deg:+.3f} deg "
            f"(TCP={reset_tcp_deg:+.3f}), "
            f"close={close_bulb_deg:+.3f} deg "
            f"(TCP={close_tcp_deg:+.3f})"
        )

    def _report_rotation_transmission_summary(self) -> None:
        if not self.rotation_transmission_samples:
            return
        total_input = sum(sample[0] for sample in self.rotation_transmission_samples)
        total_output = sum(sample[1] for sample in self.rotation_transmission_samples)
        ratio = total_output / total_input if total_input > 1.0e-6 else math.nan
        print(
            "[Rflyarm] physical rotation transmission summary: "
            f"samples={len(self.rotation_transmission_samples)}, "
            f"TCP={total_input:.3f} deg, bulb={total_output:.3f} deg, "
            f"ratio={ratio:.4f}"
        )

    def run_sequence(
        self,
        *,
        fixed_platform: bool = False,
        removal_twist_cycles: int = REMOVAL_TWIST_CYCLES,
    ) -> None:
        self.wait_until_ready()

        if fixed_platform:
            self._verify_fixed_platform()
        else:
            takeoff_pose_sequence = self.drone_pose_sequence
            takeoff_task_sequence = self.publish_takeoff()
            print("[Rflyarm] sent /task/command action=takeoff")
            self.wait_for_takeoff_enabled(after_sequence=takeoff_task_sequence)
            self._wait_for_takeoff_height(after_sequence=takeoff_pose_sequence)

            precontact_sequence = self.publish_drone_target(PLATFORM_PRECONTACT_TARGET)
            self._wait_for_platform_target(
                PLATFORM_PRECONTACT_TARGET,
                after_sequence=precontact_sequence,
            )
            contact_sequence = self.publish_drone_target(PLATFORM_TARGET)
            self._wait_for_platform_target(
                PLATFORM_TARGET,
                after_sequence=contact_sequence,
                minimum_z_m=CEILING_CONTACT_MIN_Z_M,
                stable_duration_s=PLATFORM_CONTACT_STABLE_DURATION_S,
                require_position_tolerance=False,
            )

            lock_sequence = self.publish_platform_lock(True)
            self.wait_for_platform_lock(True, after_sequence=lock_sequence)
            print("[Rflyarm] platform locked through /task/command")

        self._move_ee(ARM_PREGRASP_TARGET, "pre-grasp")
        self._move_ee(ARM_GRASP_TARGET, "grasp")

        # Both rotation endpoints have the exact same Cartesian position.  A
        # Cartesian-space trajectory should therefore have zero commanded
        # translation; /arm/ee_pos is sampled to report the physical maximum.
        self._start_position_deviation_monitor()
        for cycle in range(1, removal_twist_cycles + 1):
            print(f"[Rflyarm] removal rotation {cycle}/{removal_twist_cycles}")
            open_sequence = self.publish_gripper(GRIPPER_NORMALIZED_MAX)
            self._wait_for_gripper_open(
                after_sequence=open_sequence,
                label=f"open {cycle}",
            )
            opened_rotation_state = self._sample_rotation_state(f"open {cycle}")
            self._move_ee(ARM_ROTATION_START_TARGET, f"rotation start {cycle}")
            start_rotation_state = self._sample_rotation_state(
                f"rotation start {cycle}"
            )
            grip_sequence = self.publish_gripper(GRIPPER_NORMALIZED_MIN)
            self._wait_for_gripper_close(
                after_sequence=grip_sequence,
                label=f"close {cycle}",
            )
            closed_rotation_state = self._sample_rotation_state(f"close {cycle}")
            self._move_ee(ARM_ROTATION_END_TARGET, f"rotation end {cycle}")
            end_rotation_state = self._sample_rotation_state(f"rotation end {cycle}")
            self._report_rotation_transmission(
                cycle,
                opened_rotation_state,
                start_rotation_state,
                closed_rotation_state,
                end_rotation_state,
            )

        self._stop_position_deviation_monitor()
        self._report_rotation_transmission_summary()
        if fixed_platform:
            print(
                f"[Rflyarm] fixed-platform sequence complete after "
                f"{removal_twist_cycles} prescribed rotations; "
                f"current bulb_state={self.task_state.bulb_state}; "
                "no further commands will be issued and the platform remains locked"
            )
            return

        if self.task_state.bulb_state != "UNLOCKED":
            print(
                f"[Rflyarm] {removal_twist_cycles} rotations complete; "
                "bulb is not yet UNLOCKED, "
                "waiting for the physical screw state"
            )
        self.wait_for_bulb_state("UNLOCKED")
        print("[Rflyarm] bulb state is UNLOCKED; removal confirmed")

        unlock_sequence = self.publish_platform_lock(False)
        self.wait_for_platform_lock(False, after_sequence=unlock_sequence)
        landing_sequence = self.publish_drone_target(LANDING_TARGET)
        self.wait_for_drone_target(
            LANDING_TARGET,
            after_sequence=landing_sequence,
            tolerance_m=0.04,
            speed_limit_mps=0.08,
        )
        print(
            "[Rflyarm] bulb-removal sequence complete; "
            f"landing target reached at z={LANDING_TARGET[2]:.3f} m"
        )

    def run_fixed_idle(self) -> None:
        """Confirm the fixed startup state without publishing a command."""

        self.wait_until_ready()
        self._verify_fixed_platform()
        print(
            "[Rflyarm] fixed platform ready; no control commands will be issued"
        )


def _wait_for_simulator_exit(
    node: RflyarmTaskClient,
    simulator,
) -> int:
    """Keep the terminal client alive while the simulator continues running."""

    print(
        "[Rflyarm] control sequence complete; "
        "no further commands will be issued; waiting for simulator exit"
    )
    while True:
        return_code = simulator.poll()
        if return_code is not None:
            print(
                "[Rflyarm] simulator exited while client was waiting: "
                f"return_code={return_code}"
            )
            return int(return_code)
        if not rclpy.ok():
            raise RuntimeError("ROS 2 stopped while the simulator is still running")
        rclpy.spin_once(node, timeout_sec=0.5)


def main() -> int:
    arguments = sys.argv[1:]
    if arguments not in (
        [],
        [FIXED_ARGUMENT],
        [FIXED_REMOVE_ARGUMENT],
        [FIXED_REMOVE_ONCE_ARGUMENT],
    ):
        print(
            "Usage: ./remove_bulb.py [--fixed | --fixed-remove | --fixed-remove-once]",
            file=sys.stderr,
        )
        return 2
    fixed_platform = arguments in (
        [FIXED_ARGUMENT],
        [FIXED_REMOVE_ARGUMENT],
        [FIXED_REMOVE_ONCE_ARGUMENT],
    )
    fixed_removal = arguments == [FIXED_REMOVE_ARGUMENT]
    fixed_removal_once = arguments == [FIXED_REMOVE_ONCE_ARGUMENT]
    if fixed_platform:
        os.environ[FIXED_PLATFORM_ENV] = "1"
    else:
        os.environ.pop(FIXED_PLATFORM_ENV, None)

    simulator = None
    node: BulbRemovalDemo | None = None
    try:
        simulator = start_simulator()
        rclpy.init(args=None)
        node = BulbRemovalDemo(simulator)
        if fixed_removal:
            node.run_sequence(fixed_platform=True)
        elif fixed_removal_once:
            node.run_sequence(
                fixed_platform=True,
                removal_twist_cycles=1,
            )
        elif fixed_platform:
            node.run_fixed_idle()
        else:
            node.run_sequence()
        return_code = _wait_for_simulator_exit(node, simulator)
        if return_code != 0:
            raise RuntimeError(
                f"simulator exited with non-zero return code {return_code}"
            )
        return return_code
    except KeyboardInterrupt:
        print("[Rflyarm] bulb-removal demo interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[Rflyarm] bulb-removal demo failed: {exc}", file=sys.stderr)
        return 1
    finally:
        try:
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        finally:
            stop_simulator(simulator)


if __name__ == "__main__":
    raise SystemExit(main())


r"""
---------------------------------------------------------------------------
等效的手动 ROS 2 时序

在终端一先运行：
  ./run_simulation.py

在终端二依次执行以下命令，并严格按上方流程切换条件表判断到位。
ArmReady 的四项条件如下，必须同时连续满足 0.20 s：
  1. TCP 三维位置误差模 < 0.010 m；
  2. pitch、roll 最大包角误差 < 0.03 rad；
  3. TCP 三维线速度模 < 0.002 m/s；
  4. pitch、roll 姿态速度模 < 0.02 rad/s。
连续计时使用 /clock；任意一帧不满足全部条件即清零重计。

夹爪 ``/joint_command`` 和 ``/joint_states`` 中的 ``gripper.position``
统一使用归一化值 [-1, +1]：-1 为关闭，+1 为打开，0 及其他中间值均可
直接命令。仿真内部仍将其映射为物理主关节角度 [-pi/6, +pi/6] rad；
``velocity`` 和 ``effort`` 仍分别使用 rad/s 和 N*m。

1. 起飞；/task/states 中 takeoff_enabled=true，且 /drone/pose 中 z >= 0.90 m 后继续：
  ros2 topic pub --once /task/command std_msgs/msg/String "{data: '{\"action\":\"takeoff\"}'}"

2. 飞行平台预接触；三维位置误差模 < 0.01 m，三维速度模 < 0.01 m/s 后继续：
  ros2 topic pub --once /drone/cmd_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: {position: {x: 0.06, y: -0.2, z: 7.74}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

3. 飞行平台接触天花板；三维速度模 < 0.01 m/s，且 z >= 7.751 m，全部连续保持 0.20 s 后继续：
  ros2 topic pub --once /drone/cmd_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: {position: {x: 0.06, y: -0.2, z: 7.8}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"

4. 锁定飞行平台；/task/states 中 platform_locked=true 后继续：
  ros2 topic pub --once /task/command std_msgs/msg/String "{data: '{\"action\":\"platform_lock\",\"enabled\":true}'}"

5. 机械臂预抓取位置；ArmReady 后继续：
  ros2 topic pub --once /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray "{data: [0.0, 0.2, 0.55, 1.57, 1.57]}"

6. 机械臂抓取过渡位置；ArmReady 后继续：
  ros2 topic pub --once /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray "{data: [0.0, 0.2, 0.563, 1.57, 1.57]}"

7. 以下四条命令按顺序循环 5 次：

  7.1 打开夹爪；gripper.position 接近 +1（物理角度误差 < 0.05 rad），且角速度绝对值 < 0.01 rad/s，全部连续满足 0.20 s 后继续：
  ros2 topic pub --once /joint_command sensor_msgs/msg/JointState "{name: [gripper], position: [1.0]}"

  7.2 旋转起点；ArmReady 后继续：
  ros2 topic pub --once /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray "{data: [0.0, 0.2, 0.563, 0.95, 1.57]}"

  7.3 关闭夹爪；gripper.position <= -0.763944（对应物理角度 <= -0.40 rad）或力矩绝对值 >= 3.6 N*m，且角速度绝对值 < 0.02 rad/s，全部连续满足 0.30 s 后继续：
  ros2 topic pub --once /joint_command sensor_msgs/msg/JointState "{name: [gripper], position: [-1.0]}"

  7.4 旋转终点；ArmReady 后继续：
  ros2 topic pub --once /arm/cmd_ee_pos std_msgs/msg/Float64MultiArray "{data: [0.0, 0.2, 0.563, 1.57, 1.57]}"

8. 五次循环完成后监控灯泡的物理状态：
  ros2 topic echo /task/states --field data | jq -Rr 'fromjson? | .bulb_state'
  等待 JSON 中的 bulb_state 变为 "UNLOCKED"。

9. 解锁飞行平台；/task/states 中 platform_locked=false 后继续：
  ros2 topic pub --once /task/command std_msgs/msg/String "{data: '{\"action\":\"platform_lock\",\"enabled\":false}'}"

10. 降落至 (0, 0, 1.0) m：
  ros2 topic pub --once /drone/cmd_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: {position: {x: 0.0, y: 0.0, z: 0.0}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"
"""
