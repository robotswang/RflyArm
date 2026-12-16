#!/usr/bin/env python3
"""Run one fixed-platform bulb-removal stroke and then stop Isaac Sim.

This entrypoint owns the fixed-remove-once client logic locally.  It talks to
the existing simulator through the public ROS 2 contract, but does not import
the repository's top-level demonstration script.  The platform is initialized
at the ceiling pose by an environment variable inherited by ``run_simulation``
and the arm performs one open/close/rotate stroke.  An IL caller may set
``RFLYARM_IL_COMPLETION_MARKER`` to receive an atomic JSON result after the
stroke; without that variable the script has no marker-file side effect.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROS_BOOTSTRAP_MARKER = "RFLYARM_IL_FIXED_REMOVE_ONCE_ROS_BOOTSTRAPPED"
FIXED_PLATFORM_ENV = "RFLYARM_REMOVE_BULB_FIXED_PLATFORM"
# The marker is deliberately opt-in.  The normal fixed-remove-once entrypoint
# has no filesystem side effects; the IL launcher supplies a unique path for
# each collection run when it needs an inter-process completion signal.
COMPLETION_MARKER_ENV = "RFLYARM_IL_COMPLETION_MARKER"
COMPLETION_MARKER_SCHEMA = "rflyarm_il_fixed_remove_once_completion_v1"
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
    complete absence of both variables preserves the original fixed-platform
    direct-run behaviour.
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
    """Atomically publish the fixed-stroke completion result for IL.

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


if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__" and os.environ.get(ROS_BOOTSTRAP_MARKER) != "1":
    _configure_visualizer_from_cli(sys.argv[1:])

if __name__ == "__main__":
    from rflyarm.launch.bootstrap import bootstrap_ros
    bootstrap_ros(__file__, ROS_BOOTSTRAP_MARKER)

import rclpy

from simulation.ros.task_client import start_simulator, stop_simulator


PLATFORM_OFFSET_X_M, PLATFORM_OFFSET_Y_M = _platform_offset_from_environment()
FIXED_PLATFORM_NOMINAL_POSITION = (0.06, -0.2, 7.751665)
FIXED_PLATFORM_POSITION = (
    FIXED_PLATFORM_NOMINAL_POSITION[0] + PLATFORM_OFFSET_X_M,
    FIXED_PLATFORM_NOMINAL_POSITION[1] + PLATFORM_OFFSET_Y_M,
    FIXED_PLATFORM_NOMINAL_POSITION[2],
)
FIXED_PLATFORM_ORIENTATION_XYZW = (0.0, 0.0, 0.0, 1.0)
FIXED_PLATFORM_POSITION_TOLERANCE_M = 1.0e-4
FIXED_PLATFORM_QUATERNION_TOLERANCE = 1.0e-5


def _compensate_tcp_target(
    target: tuple[float, float, float, float, float],
    *,
    offset_xy: tuple[float, float] | None = None,
) -> tuple[float, float, float, float, float]:
    """Express a nominal bulb-relative TCP target from the shifted platform.

    The bulb stays fixed in world coordinates.  Translating the complete
    platform/arm by ``(+dx, +dy)`` therefore requires ``(-dx, -dy)`` in the
    flight-base Cartesian command; height and both commanded angles are
    unchanged.
    """

    dx, dy = (
        (PLATFORM_OFFSET_X_M, PLATFORM_OFFSET_Y_M)
        if offset_xy is None
        else (float(offset_xy[0]), float(offset_xy[1]))
    )
    return (target[0] - dx, target[1] - dy, *target[2:])


PREGRASP_NOMINAL_TARGET = (0.0, 0.2, 0.55, 1.57, 1.57)
GRASP_NOMINAL_TARGET = (0.0, 0.2, 0.563, 1.57, 1.57)
ROTATION_START_NOMINAL_TARGET = (0.0, 0.2, 0.563, 0.95, 1.57)
PREGRASP_TARGET = _compensate_tcp_target(PREGRASP_NOMINAL_TARGET)
GRASP_TARGET = _compensate_tcp_target(GRASP_NOMINAL_TARGET)
ROTATION_START_TARGET = _compensate_tcp_target(ROTATION_START_NOMINAL_TARGET)
ROTATION_END_TARGET = GRASP_TARGET
ROTATION_POSITION = ROTATION_END_TARGET[:3]

from tasks.bulb_removal.sequence import SingleStrokeClient


class FixedRemoveOnceClient(SingleStrokeClient):
    """ROS client for exactly one fixed-platform removal stroke."""

    pregrasp = PREGRASP_TARGET
    grasp = GRASP_TARGET
    rotation_start = ROTATION_START_TARGET
    rotation_end = ROTATION_END_TARGET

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
        super().__init__("rflyarm_il_fixed_remove_once", simulator=simulator)

    def _verify_fixed_platform(self) -> None:
        """Require the simulator's fixed startup pose before moving the arm."""

        if self.drone_pose is None:
            raise RuntimeError("Fixed platform pose feedback is unavailable")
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

    def run_once(self) -> None:
        """Execute the fixed-platform sequence and return after one stroke."""

        self.wait_until_ready()
        self._verify_fixed_platform()
        self.execute_stroke()
        print(
            "[Rflyarm] fixed-platform one-stroke sequence complete; "
            f"current bulb_state={self.task_state.bulb_state}; "
            "platform remains locked"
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
    os.environ[FIXED_PLATFORM_ENV] = "1"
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
        simulator = start_simulator()
        rclpy.init(args=None)
        node = FixedRemoveOnceClient(simulator)
        node.run_once()
        print("[Rflyarm] one-stroke rotation finished; stopping simulator")
        exit_code = 0
        status = "success"
    except KeyboardInterrupt:
        failure = "KeyboardInterrupt"
        print("[Rflyarm] fixed one-stroke demo interrupted", file=sys.stderr)
        exit_code = 130
    except Exception as error:
        failure = error
        print(
            f"[Rflyarm] fixed one-stroke demo failed: {error}",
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
