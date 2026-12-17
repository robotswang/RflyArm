"""Common ROS feedback and measured stability conditions for removal tasks."""

from __future__ import annotations

import math

from simulation.ros.task_client import RflyarmTaskClient


ARM_POSITION_TOLERANCE_M = 0.010
ARM_ANGLE_TOLERANCE_RAD = 0.03
ARM_LINEAR_SPEED_LIMIT_M_S = 0.002
ARM_ANGULAR_SPEED_LIMIT_RAD_S = 0.02
ARM_STABLE_DURATION_S = 0.20

GRIPPER_CLOSED_ANGLE_MAX_RAD = -0.40
GRIPPER_CONTACT_TORQUE_N_M = 3.6
GRIPPER_CLOSE_SPEED_LIMIT_RAD_S = 0.02
GRIPPER_CLOSE_STABLE_DURATION_S = 0.30
GRIPPER_OPEN_ANGLE_TOLERANCE_RAD = 0.05
GRIPPER_OPEN_SPEED_LIMIT_RAD_S = 0.01
GRIPPER_OPEN_STABLE_DURATION_S = 0.20


def _wrapped_angle_delta(current: float, previous: float) -> float:
    """Return a signed angle difference in ``[-pi, pi]``."""

    return math.atan2(math.sin(current - previous), math.cos(current - previous))


class RemovalClient(RflyarmTaskClient):
    """Observe measured motion and wait for fresh stable samples in simulation time."""

    def _joint_callback(self, message) -> None:
        """Track physical gripper speed and measured actuator effort."""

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
        """Track TCP speeds and the constant-position rotation error."""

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
                    self.tcp_angular_speed_rad_s = math.sqrt(
                        sum(
                            (_wrapped_angle_delta(current, old) / elapsed) ** 2
                            for current, old in zip(pose[3:], previous_pose[3:])
                        )
                    )
                else:
                    # A duplicate simulation timestamp is not evidence of a
                    # settled TCP; require a fresh timed sample next time.
                    self.tcp_linear_speed_m_s = math.inf
                    self.tcp_angular_speed_rad_s = math.inf
            self._previous_tcp_sample = (float(self.sim_time_s), pose)

        if self._monitored_position is None or self.ee_position is None:
            return
        deviation = math.sqrt(
            sum(
                (actual - expected) ** 2
                for actual, expected in zip(self.ee_position[:3], self._monitored_position)
            )
        )
        self.maximum_position_deviation_m = max(
            self.maximum_position_deviation_m,
            deviation,
        )
        self.position_deviation_samples += 1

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
                sum((actual - desired) ** 2 for actual, desired in zip(self.ee_position[:3], target[:3]))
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
        except TimeoutError as error:
            raise TimeoutError(
                f"{error}; position error={last[0]:.5f} m, "
                f"angle error={last[1]:.5f} rad, "
                f"linear speed={last[2]:.5f} m/s, "
                f"angular speed={last[3]:.5f} rad/s, "
                f"stable={last[4]:.3f}/{ARM_STABLE_DURATION_S:.3f} s"
            ) from error

    def _move_ee(self, target: tuple[float, ...], label: str) -> None:
        sequence = self.publish_ee_target(target)
        print(f"[Rflyarm] moving TCP: {label} -> {target}")
        self._wait_for_arm_ready(target, after_sequence=sequence, label=label)
