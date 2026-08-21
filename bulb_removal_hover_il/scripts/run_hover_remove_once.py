#!/usr/bin/env python3
"""Start RFlyArm already airborne, run one removal stroke, and stop Isaac Sim.

This entrypoint owns the hover-remove-once client logic locally.  The simulator
initializes the free platform at ``(0.06, -0.2, 7.701665)`` with identity
orientation, zero velocity, active rotors, and the hover controller already
engaged.  The arm then performs the existing open/close/rotate stroke with its
TCP targets raised by 0.05 m.  An IL caller may set
``RFLYARM_IL_COMPLETION_MARKER`` to receive an atomic JSON result after the
stroke; without that variable the script has no marker-file side effect.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOVER_SIMULATION_LAUNCHER = Path(__file__).resolve().with_name(
    "run_hover_simulation.py"
)
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
ROS_PYTHON = Path("/usr/bin/python3")
ROS_BOOTSTRAP_MARKER = "RFLYARM_IL_HOVER_REMOVE_ONCE_ROS_BOOTSTRAPPED"
INITIAL_AIRBORNE_POSE_ENV = "RFLYARM_INITIAL_AIRBORNE_POSE"
# The marker is deliberately opt-in.  The normal hover-remove-once entrypoint
# has no filesystem side effects; the IL launcher supplies a unique path for
# each collection run when it needs an inter-process completion signal.
COMPLETION_MARKER_ENV = "RFLYARM_IL_COMPLETION_MARKER"
COMPLETION_MARKER_SCHEMA = "rflyarm_il_hover_remove_once_completion_v1"
PLATFORM_DX_ENV = "RFLYARM_IL_PLATFORM_DX_M"
PLATFORM_DY_ENV = "RFLYARM_IL_PLATFORM_DY_M"
VIZ_ENV = "RFLYARM_IL_VIZ"
VIZ_CHOICES = ("kit", "none")

PLATFORM_X_OFFSET_MIN_M = -0.005
PLATFORM_X_OFFSET_MAX_M = 0.005
PLATFORM_Y_OFFSET_MIN_M = -0.010
PLATFORM_Y_OFFSET_MAX_M = 0.0


def _platform_offset_from_environment() -> tuple[float, float]:
    """Return the internal per-episode platform offset in metres.

    Dataset collection supplies both values to the simulator child.  Requiring
    an all-or-nothing pair prevents a partially configured episode, while the
    complete absence of both variables preserves the nominal hover pose.
    """

    raw_dx = os.environ.get(PLATFORM_DX_ENV)
    raw_dy = os.environ.get(PLATFORM_DY_ENV)
    if raw_dx is None and raw_dy is None:
        return (0.0, 0.0)
    if raw_dx is None or raw_dy is None:
        missing = PLATFORM_DX_ENV if raw_dx is None else PLATFORM_DY_ENV
        raise RuntimeError(
            f"platform offset environment variables must be supplied together; "
            f"missing {missing}"
        )
    try:
        dx = float(raw_dx)
        dy = float(raw_dy)
    except ValueError as error:
        raise RuntimeError("platform offsets must be finite decimal metres") from error
    if not math.isfinite(dx) or not math.isfinite(dy):
        raise RuntimeError("platform offsets must be finite decimal metres")
    if not PLATFORM_X_OFFSET_MIN_M <= dx <= PLATFORM_X_OFFSET_MAX_M:
        raise RuntimeError(
            f"{PLATFORM_DX_ENV}={dx!r} is outside "
            f"[{PLATFORM_X_OFFSET_MIN_M}, {PLATFORM_X_OFFSET_MAX_M}] m"
        )
    if not PLATFORM_Y_OFFSET_MIN_M <= dy <= PLATFORM_Y_OFFSET_MAX_M:
        raise RuntimeError(
            f"{PLATFORM_DY_ENV}={dy!r} is outside "
            f"[{PLATFORM_Y_OFFSET_MIN_M}, {PLATFORM_Y_OFFSET_MAX_M}] m"
        )
    return (dx, dy)


def _completion_marker_path() -> Path | None:
    """Return the opt-in completion marker path, if one was configured."""

    value = os.environ.get(COMPLETION_MARKER_ENV, "").strip()
    if not value:
        return None
    return Path(value).expanduser()


def _finite_or_none(value: object) -> float | None:
    """Convert optional telemetry to a JSON-safe finite float."""

    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


def _error_text(error: BaseException | str | None) -> str | None:
    """Return a concise, stable error description for the marker payload."""

    if error is None:
        return None
    if isinstance(error, BaseException):
        return f"{type(error).__name__}: {error}"
    return str(error)


def _write_completion_marker(
    *,
    status: str,
    exit_code: int,
    client: object | None = None,
    error: BaseException | str | None = None,
) -> None:
    """Atomically publish the hover-stroke completion result for IL.

    The marker is intentionally controlled solely by an environment variable,
    so ordinary demonstrations do not create files.  A temporary file is
    written and fsynced in the destination directory before ``os.replace``;
    readers therefore observe either the previous complete JSON document or
    the new complete document, never a partially written file.

    Marker write failures are reported but do not replace the demonstration's
    original exit status.  The launcher can consequently treat a missing
    marker as a timeout/failure without masking the underlying simulator error.
    """

    if status not in {"running", "success", "failure"}:
        raise ValueError(f"unsupported completion marker status: {status!r}")
    marker_path = _completion_marker_path()
    if marker_path is None:
        return

    final_rotation_rad = _finite_or_none(
        getattr(client, "final_rotation_rad", None)
    )
    simulation_time_s = _finite_or_none(getattr(client, "final_rotation_sim_time_s", None))
    if simulation_time_s is None:
        simulation_time_s = _finite_or_none(getattr(client, "sim_time_s", None))
    simulation_time_ns = (
        int(round(simulation_time_s * 1.0e9))
        if simulation_time_s is not None
        else None
    )
    payload = {
        "schema": COMPLETION_MARKER_SCHEMA,
        "status": status,
        "success": status == "success",
        "completed": status == "success",
        "exit_code": int(exit_code),
        "final_rotation_rad": final_rotation_rad,
        "final_rotation_deg": (
            math.degrees(final_rotation_rad)
            if final_rotation_rad is not None
            else None
        ),
        "simulation_time_s": simulation_time_s,
        "simulation_time_ns": simulation_time_ns,
        "error": _error_text(error),
        "pid": os.getpid(),
        "written_at_unix_s": time.time(),
    }

    temporary_path: Path | None = None
    try:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{marker_path.name}.",
            suffix=".tmp",
            dir=str(marker_path.parent),
            text=True,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, marker_path)
        temporary_path = None
    except Exception as marker_error:
        print(
            f"[Rflyarm] could not write completion marker {marker_path}: "
            f"{type(marker_error).__name__}: {marker_error}",
            file=sys.stderr,
        )
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def _configure_visualizer_from_cli(argv: list[str]) -> str:
    """Accept only ``--viz`` and preserve it across the ROS re-exec."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viz", choices=VIZ_CHOICES, default="kit")
    mode = str(parser.parse_args(argv).viz)
    os.environ[VIZ_ENV] = mode
    return mode


def _bootstrap_ros() -> None:
    """Re-exec through ROS 2 Humble, matching the simulator's ROS runtime."""

    if os.environ.get(ROS_BOOTSTRAP_MARKER) == "1":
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
    environment[ROS_BOOTSTRAP_MARKER] = "1"
    command = [
        "/usr/bin/bash",
        "-c",
        'set -e; source "$1"; shift; exec "$@"',
        "run_hover_remove_once.py",
        str(ROS_SETUP),
        str(ROS_PYTHON),
        str(Path(__file__).resolve()),
    ]
    os.execve(command[0], command, environment)


# The script is located two directories below the RflyArm project root.  Add the
# root before importing ``simulation`` because Python otherwise puts only this
# script's directory on sys.path when invoked by absolute path.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__" and os.environ.get(ROS_BOOTSTRAP_MARKER) != "1":
    _configure_visualizer_from_cli(sys.argv[1:])

_bootstrap_ros()

import rclpy

from simulation.ros.task_client import RflyarmTaskClient, stop_simulator
from simulation.robot.spec import (
    GRIPPER_MAX_ANGLE_RAD,
    GRIPPER_NORMALIZED_MAX,
    GRIPPER_NORMALIZED_MIN,
)


def start_hover_simulator() -> subprocess.Popen:
    """Start the hover-specific Isaac Lab launcher in its own process group."""

    if not HOVER_SIMULATION_LAUNCHER.is_file():
        raise FileNotFoundError(
            f"Hover simulation launcher not found: {HOVER_SIMULATION_LAUNCHER}"
        )
    return subprocess.Popen(
        [str(ROS_PYTHON), str(HOVER_SIMULATION_LAUNCHER)],
        cwd=PROJECT_ROOT,
        start_new_session=True,
    )


PLATFORM_OFFSET_X_M, PLATFORM_OFFSET_Y_M = _platform_offset_from_environment()
HOVER_PLATFORM_NOMINAL_POSITION = (0.06, -0.2, 7.701665)
HOVER_PLATFORM_POSITION = (
    HOVER_PLATFORM_NOMINAL_POSITION[0] + PLATFORM_OFFSET_X_M,
    HOVER_PLATFORM_NOMINAL_POSITION[1] + PLATFORM_OFFSET_Y_M,
    HOVER_PLATFORM_NOMINAL_POSITION[2],
)
HOVER_PLATFORM_ORIENTATION_XYZW = (0.0, 0.0, 0.0, 1.0)
HOVER_POSITION_TOLERANCE_M = 0.01
HOVER_QUATERNION_TOLERANCE = 0.01
HOVER_SPEED_LIMIT_M_S = 0.01
HOVER_ANGULAR_SPEED_LIMIT_RAD_S = 0.02
HOVER_STABLE_DURATION_S = 0.20
BULB_RELEASE_STROKE_DEG = 180.0
SUCCESS_ROTATION_DEG = 30.0


# PREGRASP/GRASP/rotation targets are reduced TCP coordinates in the
# flight-base FLU frame.  Apply the episode's initial XY platform offset once
# so the local Cartesian stroke remains aligned with the fixed world bulb;
# the command is not retargeted against platform motion at runtime.
LOCAL_TARGET_X_M = -PLATFORM_OFFSET_X_M
LOCAL_TARGET_Y_M = 0.2 - PLATFORM_OFFSET_Y_M
PREGRASP_TARGET = (LOCAL_TARGET_X_M, LOCAL_TARGET_Y_M, 0.600, 1.57, 1.57)
GRASP_TARGET = (LOCAL_TARGET_X_M, LOCAL_TARGET_Y_M, 0.613, 1.57, 1.57)
ROTATION_START_TARGET = (
    LOCAL_TARGET_X_M,
    LOCAL_TARGET_Y_M,
    0.613,
    0.95,
    1.57,
)
ROTATION_END_TARGET = GRASP_TARGET
ROTATION_POSITION = ROTATION_END_TARGET[:3]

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


class HoverRemoveOnceClient(RflyarmTaskClient):
    """ROS client for exactly one free-hover removal stroke."""

    def __init__(self, simulator=None) -> None:
        self._monitored_position: tuple[float, float, float] | None = None
        self.maximum_position_deviation_m = 0.0
        self.position_deviation_samples = 0
        # Populated only after the final fresh rotation sample.  The IL
        # completion marker reads these values after the complete stroke, so
        # crossing the success threshold cannot terminate collection early.
        self.final_rotation_rad: float | None = None
        self.final_rotation_sim_time_s: float | None = None
        self.tcp_linear_speed_m_s = math.inf
        self.tcp_angular_speed_rad_s = math.inf
        self._previous_tcp_sample: tuple[float, tuple[float, ...]] | None = None
        self.gripper_angle_speed_rad_s = math.inf
        self._previous_gripper_sample: tuple[float, float] | None = None
        self.joint_efforts: dict[str, float] = {}
        self.rotation_transmission_samples: list[tuple[float, float, float]] = []
        super().__init__("rflyarm_il_hover_remove_once", simulator=simulator)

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
        """Track body-frame TCP speeds and constant-position rotation error."""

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
                            (
                                _wrapped_angle_delta(current, old) / elapsed
                            )
                            ** 2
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

    def _wait_for_initial_hover(self) -> None:
        """Require a fresh, continuously stable free-hover state."""

        stable_since_s: float | None = None
        last_drone_sequence = self.drone_pose_sequence
        last = (math.inf, math.inf, math.inf, math.inf, 0.0, None)

        def stable_hover() -> bool:
            nonlocal stable_since_s, last_drone_sequence, last
            if (
                self.drone_pose is None
                or self.sim_time_s is None
                or self.drone_pose_sequence == last_drone_sequence
            ):
                return False
            last_drone_sequence = self.drone_pose_sequence

            pose = self.drone_pose.pose
            position = (
                float(pose.position.x),
                float(pose.position.y),
                float(pose.position.z),
            )
            quaternion = (
                float(pose.orientation.x),
                float(pose.orientation.y),
                float(pose.orientation.z),
                float(pose.orientation.w),
            )
            position_error = math.dist(position, HOVER_PLATFORM_POSITION)
            quaternion_error = min(
                math.dist(quaternion, HOVER_PLATFORM_ORIENTATION_XYZW),
                math.dist(
                    quaternion,
                    tuple(-value for value in HOVER_PLATFORM_ORIENTATION_XYZW),
                ),
            )
            if self.drone_linear_velocity is None or self.drone_angular_velocity is None:
                speed = math.inf
                angular_speed = math.inf
            else:
                speed = math.sqrt(sum(value * value for value in self.drone_linear_velocity))
                angular_speed = math.sqrt(
                    sum(value * value for value in self.drone_angular_velocity)
                )
            takeoff_enabled = self.task_state.takeoff_enabled
            stable = (
                position_error <= HOVER_POSITION_TOLERANCE_M
                and quaternion_error <= HOVER_QUATERNION_TOLERANCE
                and speed <= HOVER_SPEED_LIMIT_M_S
                and angular_speed <= HOVER_ANGULAR_SPEED_LIMIT_RAD_S
                and takeoff_enabled is True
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
                quaternion_error,
                speed,
                angular_speed,
                stable_elapsed_s,
                takeoff_enabled,
            )
            return stable and stable_elapsed_s >= HOVER_STABLE_DURATION_S

        try:
            self.spin_until(stable_hover, "initial free hover")
        except TimeoutError as error:
            raise TimeoutError(
                f"{error}; position error={last[0]:.6f} m, "
                f"quaternion error={last[1]:.6f}, speed={last[2]:.6f} m/s, "
                f"angular speed={last[3]:.6f} rad/s, "
                f"stable={last[4]:.3f}/{HOVER_STABLE_DURATION_S:.3f} s, "
                f"takeoff_enabled={last[5]}"
            ) from error
        print(
            "[Rflyarm] initial free hover confirmed: "
            f"position={HOVER_PLATFORM_POSITION}, "
            f"orientation_xyzw={HOVER_PLATFORM_ORIENTATION_XYZW}, "
            f"stable={HOVER_STABLE_DURATION_S:.2f} s"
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
        except TimeoutError as error:
            raise TimeoutError(
                f"{error}; position error={last[0]:.5f} m, "
                f"angle error={last[1]:.5f} rad, "
                f"linear speed={last[2]:.5f} m/s, "
                f"angular speed={last[3]:.5f} rad/s, "
                f"stable={last[4]:.3f}/{ARM_STABLE_DURATION_S:.3f} s"
            ) from error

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
            self.spin_until(reached, "gripper close ready")
        except TimeoutError as error:
            raise TimeoutError(
                f"{error}; angle={last[0]:.4f} rad, torque={last[1]:.4f} N*m, "
                f"angle speed={last[2]:.5f} rad/s, "
                f"stable={last[3]:.3f}/{GRIPPER_CLOSE_STABLE_DURATION_S:.3f} s"
            ) from error

    def _move_ee(self, target: tuple[float, ...], label: str) -> None:
        sequence = self.publish_ee_target(target)
        print(f"[Rflyarm] moving TCP: {label} -> {target}")
        self._wait_for_arm_ready(target, after_sequence=sequence, label=label)

    def _start_position_deviation_monitor(self) -> None:
        self._monitored_position = tuple(float(value) for value in ROTATION_POSITION)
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
        transmission = (
            output_angle_deg / input_angle_deg
            if input_angle_deg > 1.0e-6
            else math.nan
        )
        self.rotation_transmission_samples.append(
            (input_angle_deg, output_angle_deg, transmission)
        )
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

    def run_once(self) -> None:
        """Confirm free hover, then execute the existing one-stroke sequence."""

        self.wait_until_ready()
        self._wait_for_initial_hover()
        self._move_ee(PREGRASP_TARGET, "pre-grasp")
        self._move_ee(GRASP_TARGET, "grasp")

        self._start_position_deviation_monitor()
        try:
            print("[Rflyarm] removal rotation 1/1")
            open_sequence = self.publish_gripper(GRIPPER_NORMALIZED_MAX)
            self._wait_for_gripper_open(after_sequence=open_sequence)
            opened_rotation_state = self._sample_rotation_state("open 1")

            self._move_ee(ROTATION_START_TARGET, "rotation start 1")
            start_rotation_state = self._sample_rotation_state("rotation start 1")

            close_sequence = self.publish_gripper(GRIPPER_NORMALIZED_MIN)
            self._wait_for_gripper_close(after_sequence=close_sequence)
            closed_rotation_state = self._sample_rotation_state("close 1")

            self._move_ee(ROTATION_END_TARGET, "rotation end 1")
            end_rotation_state = self._sample_rotation_state("rotation end 1")
            remaining_rotation_deg = min(
                BULB_RELEASE_STROKE_DEG,
                max(0.0, float(end_rotation_state[1])),
            )
            loosened_rotation_deg = BULB_RELEASE_STROKE_DEG - remaining_rotation_deg
            self.final_rotation_rad = math.radians(loosened_rotation_deg)
            self.final_rotation_sim_time_s = _finite_or_none(self.sim_time_s)
            self._report_rotation_transmission(
                opened_rotation_state,
                start_rotation_state,
                closed_rotation_state,
                end_rotation_state,
            )
            if loosened_rotation_deg < SUCCESS_ROTATION_DEG:
                raise RuntimeError(
                    "bulb rotation below success threshold: "
                    f"{loosened_rotation_deg:.3f} deg < {SUCCESS_ROTATION_DEG:.3f} deg"
                )
        finally:
            self._stop_position_deviation_monitor()
        self._report_summary()
        print(
            "[Rflyarm] free-hover one-stroke sequence complete; "
            f"current bulb_state={self.task_state.bulb_state}; "
            "hover controller remains active"
        )


def _cleanup(node, simulator) -> None:
    """Release ROS resources and terminate the simulator process."""

    try:
        if node is not None:
            node.destroy_node()
    finally:
        try:
            if rclpy.ok():
                rclpy.shutdown()
        finally:
            stop_simulator(simulator)


def main() -> int:
    # This entrypoint starts directly in flight.  The simulator writes this
    # pose with zero root velocity, creates no platform FixedJoint, initializes
    # the rotors at hover thrust, and engages position control on the first
    # physics step.
    os.environ[INITIAL_AIRBORNE_POSE_ENV] = json.dumps(
        {
            "position": dict(
                zip(("x", "y", "z"), HOVER_PLATFORM_POSITION, strict=True)
            ),
            "orientation": dict(
                zip(
                    ("x", "y", "z", "w"),
                    HOVER_PLATFORM_ORIENTATION_XYZW,
                    strict=True,
                )
            ),
        },
        separators=(",", ":"),
    )
    simulator = None
    node = None
    exit_code = 1
    status = "failure"
    failure: BaseException | str | None = None
    # A running marker supersedes any stale result at the configured path.
    # The launcher normally uses a unique path, but this makes direct retries
    # safe as well and gives the recorder an explicit in-progress state.
    _write_completion_marker(status="running", exit_code=exit_code)
    try:
        simulator = start_hover_simulator()
        rclpy.init(args=None)
        node = HoverRemoveOnceClient(simulator)
        node.run_once()
        print("[Rflyarm] one-stroke rotation finished; stopping simulator")
        exit_code = 0
        status = "success"
    except KeyboardInterrupt:
        failure = "KeyboardInterrupt"
        print("[Rflyarm] hover one-stroke demo interrupted", file=sys.stderr)
        exit_code = 130
    except Exception as error:
        failure = error
        print(
            f"[Rflyarm] hover one-stroke demo failed: {error}",
            file=sys.stderr,
        )
        exit_code = 1
    finally:
        _write_completion_marker(
            status=status,
            exit_code=exit_code,
            client=node,
            error=failure,
        )
        _cleanup(node, simulator)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
