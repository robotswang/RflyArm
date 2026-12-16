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
ROS_BOOTSTRAP_MARKER = "RFLYARM_IL_HOVER_REMOVE_ONCE_ROS_BOOTSTRAPPED"
INITIAL_AIRBORNE_POSE_ENV = "RFLYARM_INITIAL_AIRBORNE_POSE"
# The marker is deliberately opt-in.  The normal hover-remove-once entrypoint
# has no filesystem side effects; the IL launcher supplies a unique path for
# each collection run when it needs an inter-process completion signal.
COMPLETION_MARKER_ENV = "RFLYARM_IL_COMPLETION_MARKER"
COMPLETION_MARKER_SCHEMA = "rflyarm_il_hover_remove_once_completion_v1"
CAPTURE_HANDSHAKE_ENV = "RFLYARM_IL_CAPTURE_HANDSHAKE"
CAPTURE_HANDSHAKE_SCHEMA = "rflyarm_il_capture_handshake_v1"
CAPTURE_HANDSHAKE_TIMEOUT_S = 120.0
PLATFORM_DX_ENV = "RFLYARM_IL_PLATFORM_DX_M"
PLATFORM_DY_ENV = "RFLYARM_IL_PLATFORM_DY_M"
VIZ_ENV = "RFLYARM_IL_VIZ"
VIZ_CHOICES = ("kit", "none")

PLATFORM_X_OFFSET_MIN_M = -0.03
PLATFORM_X_OFFSET_MAX_M = 0.03
PLATFORM_Y_OFFSET_MIN_M = -0.05
PLATFORM_Y_OFFSET_MAX_M = 0.05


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


def _capture_handshake_path() -> Path | None:
    """Return the opt-in capture-handshake path configured by the launcher."""

    value = os.environ.get(CAPTURE_HANDSHAKE_ENV, "").strip()
    if not value:
        return None
    return Path(value).expanduser()


def _read_json_object(path: Path, *, label: str) -> dict[str, object] | None:
    """Read an atomically published JSON object, or return ``None`` if absent."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid {label}: {path}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"{label} must contain a JSON object: {path}")
    return payload


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    """Write a small JSON protocol document without exposing partial data."""

    temporary_path: Path | None = None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent), text=True
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def _capture_metric_window(client: object | None, *, active: bool) -> None:
    """Enable or disable collection-only disturbance metric accumulation."""

    if client is not None and hasattr(client, "capture_metrics_active"):
        setattr(client, "capture_metrics_active", bool(active))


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

    if client is not None:
        metric_names = (
            "maximum_platform_position_error_m",
            "maximum_platform_linear_speed_m_s",
            "maximum_platform_angular_speed_rad_s",
            "maximum_position_deviation_m",
        )
        payload["metrics"] = {
            name: _finite_or_none(getattr(client, name, None))
            for name in metric_names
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


if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__" and os.environ.get(ROS_BOOTSTRAP_MARKER) != "1":
    _configure_visualizer_from_cli(sys.argv[1:])

if __name__ == "__main__":
    from rflyarm.launch.bootstrap import bootstrap_ros
    bootstrap_ros(__file__, ROS_BOOTSTRAP_MARKER)

import rclpy
from rflyarm.launch.bootstrap import ROS_PYTHON

from simulation.ros.task_client import stop_simulator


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

from tasks.bulb_removal.sequence import SingleStrokeClient


class HoverRemoveOnceClient(SingleStrokeClient):
    """ROS client for exactly one free-hover removal stroke."""

    pregrasp = PREGRASP_TARGET
    grasp = GRASP_TARGET
    rotation_start = ROTATION_START_TARGET
    rotation_end = ROTATION_END_TARGET
    minimum_rotation_deg = SUCCESS_ROTATION_DEG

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
        self.maximum_platform_position_error_m = 0.0
        self.maximum_platform_linear_speed_m_s = 0.0
        self.maximum_platform_angular_speed_rad_s = 0.0
        self.capture_metrics_active = False
        super().__init__("rflyarm_il_hover_remove_once", simulator=simulator)

    def _drone_callback(self, message) -> None:
        """Track episode-level platform disturbance for the manifest."""

        super()._drone_callback(message)
        if not self.capture_metrics_active:
            return
        position = message.pose.position
        error = math.dist(
            (float(position.x), float(position.y), float(position.z)),
            HOVER_PLATFORM_POSITION,
        )
        if math.isfinite(error):
            self.maximum_platform_position_error_m = max(
                self.maximum_platform_position_error_m, error
            )

    def _velocity_callback(self, message) -> None:
        """Track maximum measured platform linear and angular speeds."""

        super()._velocity_callback(message)
        if not self.capture_metrics_active:
            return
        if self.drone_linear_velocity is not None:
            speed = math.sqrt(sum(value * value for value in self.drone_linear_velocity))
            self.maximum_platform_linear_speed_m_s = max(
                self.maximum_platform_linear_speed_m_s, speed
            )
        if self.drone_angular_velocity is not None:
            speed = math.sqrt(sum(value * value for value in self.drone_angular_velocity))
            self.maximum_platform_angular_speed_rad_s = max(
                self.maximum_platform_angular_speed_rad_s, speed
            )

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

    def _synchronize_capture_start(self) -> None:
        """Arm the recorder and publish the exact first admissible sample time.

        Collection is optional for this demonstration entrypoint.  With no
        handshake configured, direct one-off runs behave exactly as before.
        During collection, the simulator declares that hover is stable, waits
        until the recorder has subscribed and armed itself, then publishes a
        simulation-time boundary before issuing the first arm command.
        """

        handshake_path = _capture_handshake_path()
        if handshake_path is None:
            return
        if self.sim_time_s is None:
            raise RuntimeError("capture handshake requires a simulation clock")
        ready_payload: dict[str, object] = {
            "schema": CAPTURE_HANDSHAKE_SCHEMA,
            "state": "ready",
            "ready_simulation_time_ns": int(round(self.sim_time_s * 1.0e9)),
            "platform_offset_m": {
                "x": PLATFORM_OFFSET_X_M,
                "y": PLATFORM_OFFSET_Y_M,
            },
            "pid": os.getpid(),
            "written_at_unix_s": time.time(),
        }
        _write_json_atomic(handshake_path, ready_payload)
        deadline = time.monotonic() + CAPTURE_HANDSHAKE_TIMEOUT_S
        while rclpy.ok():
            self._check_simulator()
            payload = _read_json_object(handshake_path, label="capture handshake")
            if payload is not None:
                if payload.get("schema") != CAPTURE_HANDSHAKE_SCHEMA:
                    raise RuntimeError(
                        "unexpected capture handshake schema: "
                        f"{payload.get('schema')!r}"
                    )
                state = payload.get("state")
                if state == "armed":
                    break
                if state not in {"ready", "armed"}:
                    raise RuntimeError(
                        f"unexpected capture handshake state while arming: {state!r}"
                    )
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for the hover recorder to arm")
            rclpy.spin_once(self, timeout_sec=0.02)
        else:
            raise RuntimeError("ROS 2 stopped during capture handshake")

        if self.sim_time_s is None:
            raise RuntimeError("simulation clock disappeared during capture handshake")
        if self.drone_pose is None:
            raise RuntimeError("platform pose disappeared during capture handshake")
        pose_stamp = self.drone_pose.header.stamp
        started_simulation_time_ns = (
            int(pose_stamp.sec) * 1_000_000_000 + int(pose_stamp.nanosec)
        )
        started_payload = dict(ready_payload)
        started_payload.update(
            {
                "state": "started",
                "started_simulation_time_ns": started_simulation_time_ns,
                "written_at_unix_s": time.time(),
            }
        )
        _write_json_atomic(handshake_path, started_payload)
        self.maximum_platform_position_error_m = 0.0
        self.maximum_platform_linear_speed_m_s = 0.0
        self.maximum_platform_angular_speed_rad_s = 0.0
        self.maximum_position_deviation_m = 0.0
        self.capture_metrics_active = True
        print(
            "[Rflyarm] hover recorder armed; demonstration capture boundary="
            f"{started_simulation_time_ns} ns"
        )

    def run_once(self) -> None:
        """Wait 50 seconds after readiness, confirm hover, then remove once."""

        self.wait_until_ready()
        print("[Rflyarm] simulator ready; waiting 50 seconds before removal", flush=True)
        # The simulator runs in a separate process, so hovering and camera
        # streaming continue while this command client sleeps.
        time.sleep(50)
        self._wait_for_initial_hover()
        self._synchronize_capture_start()
        self.execute_stroke()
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
        _capture_metric_window(node, active=False)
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
        _capture_metric_window(node, active=False)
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
