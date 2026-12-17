"""One-stroke demonstration shared by fixed and airborne data collection."""

from __future__ import annotations

import math

from rflyarm.core.robot_spec import (
    GRIPPER_MAX_ANGLE_RAD,
    GRIPPER_NORMALIZED_MAX,
    GRIPPER_NORMALIZED_MIN,
)
from .conditions import (
    GRIPPER_CLOSED_ANGLE_MAX_RAD,
    GRIPPER_CONTACT_TORQUE_N_M,
    GRIPPER_CLOSE_SPEED_LIMIT_RAD_S,
    GRIPPER_CLOSE_STABLE_DURATION_S,
    GRIPPER_OPEN_ANGLE_TOLERANCE_RAD,
    GRIPPER_OPEN_SPEED_LIMIT_RAD_S,
    GRIPPER_OPEN_STABLE_DURATION_S,
    RemovalClient,
    _wrapped_angle_delta,
)
from .metrics import loosened_degrees


class SingleStrokeClient(RemovalClient):
    """Scenarios supply body-relative targets and their own readiness conditions."""

    pregrasp: tuple[float, ...]
    grasp: tuple[float, ...]
    rotation_start: tuple[float, ...]
    rotation_end: tuple[float, ...]
    minimum_rotation_deg: float | None = None

    def _wait_for_gripper_open(self, *, after_sequence: int) -> None:
        stable_since_s: float | None = None
        last_joint_sequence = after_sequence
        last = (math.inf, math.inf, 0.0)

        def reached() -> bool:
            nonlocal stable_since_s, last_joint_sequence, last
            if (
                self.sim_time_s is None
                or self.joint_sequence <= after_sequence
                or self.joint_sequence == last_joint_sequence
                or "gripper" not in self.joint_positions
            ):
                return False
            last_joint_sequence = self.joint_sequence
            position_error = abs(float(self.joint_positions["gripper"]) - GRIPPER_MAX_ANGLE_RAD)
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
            self.spin_until(reached, "gripper open ready")
        except TimeoutError as error:
            raise TimeoutError(
                f"{error}; angle error={last[0]:.4f} rad, "
                f"angle speed={last[1]:.5f} rad/s, "
                f"stable={last[2]:.3f}/{GRIPPER_OPEN_STABLE_DURATION_S:.3f} s"
            ) from error

    def _wait_for_gripper_close(self, *, after_sequence: int) -> None:
        stable_since_s: float | None = None
        last_joint_sequence = after_sequence
        last = (math.inf, 0.0, math.inf, 0.0)

        def reached() -> bool:
            nonlocal stable_since_s, last_joint_sequence, last
            if (
                self.sim_time_s is None
                or self.joint_sequence <= after_sequence
                or self.joint_sequence == last_joint_sequence
                or "gripper" not in self.joint_positions
                or "gripper" not in self.joint_efforts
            ):
                return False
            last_joint_sequence = self.joint_sequence
            angle = float(self.joint_positions["gripper"])
            torque = abs(float(self.joint_efforts["gripper"]))
            angle_speed = abs(float(self.gripper_angle_speed_rad_s))
            stable = (
                angle <= GRIPPER_CLOSED_ANGLE_MAX_RAD or torque >= GRIPPER_CONTACT_TORQUE_N_M
            ) and angle_speed < GRIPPER_CLOSE_SPEED_LIMIT_RAD_S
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
            self.spin_until(reached, "gripper close ready")
        except TimeoutError as error:
            raise TimeoutError(
                f"{error}; angle={last[0]:.4f} rad, torque={last[1]:.4f} N*m, "
                f"angle speed={last[2]:.5f} rad/s, "
                f"stable={last[3]:.3f}/{GRIPPER_CLOSE_STABLE_DURATION_S:.3f} s"
            ) from error

    def _start_position_deviation_monitor(self) -> None:
        self._monitored_position = tuple(float(value) for value in self.rotation_end[:3])
        self.maximum_position_deviation_m = 0.0
        self.position_deviation_samples = 0

    def _stop_position_deviation_monitor(self) -> None:
        self._monitored_position = None
        print(
            "[Rflyarm] rotation Cartesian-position maximum deviation: "
            f"{self.maximum_position_deviation_m:.9f} m "
            f"({self.maximum_position_deviation_m * 1000.0:.6f} mm), "
            f"samples={self.position_deviation_samples}; theoretical command-path "
            "deviation=0.000000000 m"
        )

    def _sample_rotation_state(self, label: str) -> tuple[float, float]:
        """Read one fresh TCP pitch and bulb screw angle after a phase.

        ``progress_deg`` is the simulator's own accumulation of the same
        socket-relative twist this used to recompute from two quaternions
        (``progress_deg == 180 + twist_deg``), so increments are identical.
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
        current: tuple[float, float], previous: tuple[float, float]
    ) -> tuple[float, float]:
        """Wrap the TCP-pitch increment; the bulb angle is already accumulated."""

        return (
            math.degrees(_wrapped_angle_delta(current[0], previous[0])),
            current[1] - previous[1],
        )

    def _report_rotation_transmission(
        self,
        opened: tuple[float, float],
        start: tuple[float, float],
        closed: tuple[float, float],
        end: tuple[float, float],
    ) -> None:
        reset_tcp_deg, reset_bulb_deg = self._angle_delta_degrees(start, opened)
        close_tcp_deg, close_bulb_deg = self._angle_delta_degrees(closed, start)
        stroke_tcp_deg, stroke_bulb_deg = self._angle_delta_degrees(end, closed)
        input_angle_deg = abs(stroke_tcp_deg)
        output_angle_deg = abs(stroke_bulb_deg)
        transmission = output_angle_deg / input_angle_deg if input_angle_deg > 1.0e-6 else math.nan
        self.rotation_transmission_samples.append((input_angle_deg, output_angle_deg, transmission))
        print(
            "[Rflyarm] physical rotation transmission 1: "
            f"TCP={input_angle_deg:.3f} deg, "
            f"bulb={output_angle_deg:.3f} deg, ratio={transmission:.4f}"
        )
        print(
            "[Rflyarm] non-driving bulb increments 1: "
            f"open-to-start={reset_bulb_deg:+.3f} deg "
            f"(TCP={reset_tcp_deg:+.3f}), "
            f"close={close_bulb_deg:+.3f} deg "
            f"(TCP={close_tcp_deg:+.3f})"
        )

    def _report_summary(self) -> None:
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

    def execute_stroke(self) -> None:
        self._move_ee(self.pregrasp, "pre-grasp")
        self._move_ee(self.grasp, "grasp")

        self._start_position_deviation_monitor()
        try:
            print("[Rflyarm] removal rotation 1/1")
            open_sequence = self.publish_gripper(GRIPPER_NORMALIZED_MAX)
            self._wait_for_gripper_open(after_sequence=open_sequence)
            opened_rotation_state = self._sample_rotation_state("open 1")

            self._move_ee(self.rotation_start, "rotation start 1")
            start_rotation_state = self._sample_rotation_state("rotation start 1")

            close_sequence = self.publish_gripper(GRIPPER_NORMALIZED_MIN)
            self._wait_for_gripper_close(after_sequence=close_sequence)
            closed_rotation_state = self._sample_rotation_state("close 1")

            self._move_ee(self.rotation_end, "rotation end 1")
            end_rotation_state = self._sample_rotation_state("rotation end 1")
            degrees = loosened_degrees(float(end_rotation_state[1]))
            self.final_rotation_rad = math.radians(degrees)
            self.final_rotation_sim_time_s = self.sim_time_s
            self._report_rotation_transmission(
                opened_rotation_state,
                start_rotation_state,
                closed_rotation_state,
                end_rotation_state,
            )
            if self.minimum_rotation_deg is not None and degrees < self.minimum_rotation_deg:
                raise RuntimeError(
                    f"bulb rotation below success threshold: {degrees:.3f} deg < "
                    f"{self.minimum_rotation_deg:.3f} deg"
                )
        finally:
            self._stop_position_deviation_monitor()
        self._report_summary()
