"""Hover collection handshake, completion signals and per-episode measurements."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np

COMPLETION_MARKER_SCHEMA = "rflyarm_il_hover_remove_once_completion_v1"
CAPTURE_HANDSHAKE_SCHEMA = "rflyarm_il_capture_handshake_v1"
EXPECTED_SAMPLE_PERIOD_NS = 20_000_000


@dataclass(frozen=True, slots=True)
class CompletionResult:
    status: str
    final_rotation_rad: float | None
    simulation_time_ns: int | None
    error: str | None
    metrics: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class CaptureHandshake:
    state: str
    started_simulation_time_ns: int | None


class StrictSampleClock:
    """Validate an exact fixed-rate source clock after a start boundary."""

    def __init__(self, *, period_ns: int = EXPECTED_SAMPLE_PERIOD_NS) -> None:
        self.period_ns = int(period_ns)
        if self.period_ns <= 0:
            raise ValueError("sample period must be positive")
        self.last_timestamp_ns: int | None = None
        self.gap_count = 0
        self.last_delta_ns: int | None = None

    def accept(self, timestamp_ns: int) -> None:
        timestamp_ns = int(timestamp_ns)
        previous = self.last_timestamp_ns
        if previous is not None:
            delta_ns = timestamp_ns - previous
            if delta_ns != self.period_ns:
                self.gap_count += 1
                self.last_delta_ns = delta_ns
                raise RuntimeError(
                    "source sample gap: expected exactly "
                    f"{self.period_ns} ns, got {delta_ns} ns "
                    f"({previous} -> {timestamp_ns})"
                )
        self.last_timestamp_ns = timestamp_ns


class EpisodeMetrics:
    """Accumulate recorder-side disturbance and joint-speed statistics."""

    def __init__(self) -> None:
        self.frames = 0
        self.first_timestamp_ns: int | None = None
        self.last_timestamp_ns: int | None = None
        self.maximum_position_error_m = 0.0
        self.maximum_linear_speed_m_s = 0.0
        self.maximum_angular_speed_rad_s = 0.0
        self.maximum_joint_speed_rad_s = 0.0
        self._position_errors_m: list[float] = []
        self._linear_speeds_m_s: list[float] = []
        self._angular_speeds_rad_s: list[float] = []
        self._joint_speeds_rad_s: list[float] = []
        self._previous_joint_positions: np.ndarray | None = None
        self._previous_timestamp_ns: int | None = None

    def add(self, timestamp_ns: int, state: np.ndarray) -> None:
        timestamp_ns = int(timestamp_ns)
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (18,):
            raise ValueError(f"episode metric state must have shape (18,), got {state.shape}")
        if self.first_timestamp_ns is None:
            self.first_timestamp_ns = timestamp_ns
        self.last_timestamp_ns = timestamp_ns
        self.frames += 1
        position_error_m = float(np.linalg.norm(state[0:3]))
        linear_speed_m_s = float(np.linalg.norm(state[6:9]))
        angular_speed_rad_s = float(np.linalg.norm(state[9:12]))
        self._position_errors_m.append(position_error_m)
        self._linear_speeds_m_s.append(linear_speed_m_s)
        self._angular_speeds_rad_s.append(angular_speed_rad_s)
        self.maximum_position_error_m = max(self.maximum_position_error_m, position_error_m)
        self.maximum_linear_speed_m_s = max(self.maximum_linear_speed_m_s, linear_speed_m_s)
        self.maximum_angular_speed_rad_s = max(self.maximum_angular_speed_rad_s, angular_speed_rad_s)
        joints = state[12:17]
        if self._previous_joint_positions is not None and self._previous_timestamp_ns is not None:
            elapsed_s = (timestamp_ns - self._previous_timestamp_ns) * 1.0e-9
            if elapsed_s <= 0.0:
                raise ValueError("episode metric timestamps must be strictly increasing")
            speed = np.abs(joints - self._previous_joint_positions) / elapsed_s
            maximum_joint_speed_rad_s = float(np.max(speed))
            self._joint_speeds_rad_s.append(maximum_joint_speed_rad_s)
            self.maximum_joint_speed_rad_s = max(
                self.maximum_joint_speed_rad_s, maximum_joint_speed_rad_s
            )
        self._previous_joint_positions = joints.copy()
        self._previous_timestamp_ns = timestamp_ns

    def to_payload(self) -> dict[str, object]:
        def p99(values: list[float]) -> float:
            return 0.0 if not values else float(np.quantile(values, 0.99))

        duration_s = (
            0.0
            if self.first_timestamp_ns is None or self.last_timestamp_ns is None
            else (self.last_timestamp_ns - self.first_timestamp_ns) * 1.0e-9
        )
        return {
            "frames": self.frames,
            "first_simulation_time_ns": self.first_timestamp_ns,
            "last_simulation_time_ns": self.last_timestamp_ns,
            "duration_s": duration_s,
            "source_period_ns": EXPECTED_SAMPLE_PERIOD_NS,
            "timestamp_gap_count": 0,
            "maximum_position_error_m": self.maximum_position_error_m,
            "p99_position_error_m": p99(self._position_errors_m),
            "maximum_linear_speed_m_s": self.maximum_linear_speed_m_s,
            "p99_linear_speed_m_s": p99(self._linear_speeds_m_s),
            "maximum_angular_speed_rad_s": self.maximum_angular_speed_rad_s,
            "p99_angular_speed_rad_s": p99(self._angular_speeds_rad_s),
            "maximum_joint_speed_rad_s": self.maximum_joint_speed_rad_s,
            "p99_joint_speed_rad_s": p99(self._joint_speeds_rad_s),
        }


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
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


def _read_capture_handshake(path: Path) -> CaptureHandshake | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid capture handshake: {path}") from error
    if not isinstance(payload, dict):
        raise RuntimeError("capture handshake must contain a JSON object")
    if payload.get("schema") != CAPTURE_HANDSHAKE_SCHEMA:
        raise RuntimeError(f"unexpected capture handshake schema: {payload.get('schema')!r}")
    state = str(payload.get("state", ""))
    if state not in {"ready", "armed", "started"}:
        raise RuntimeError(f"unexpected capture handshake state: {state!r}")
    timestamp = payload.get("started_simulation_time_ns")
    timestamp_ns = None if timestamp is None else int(timestamp)
    return CaptureHandshake(state=state, started_simulation_time_ns=timestamp_ns)


def _read_completion_marker(path: Path) -> CompletionResult | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid completion marker: {path}") from error
    if not isinstance(payload, dict):
        raise RuntimeError("completion marker must contain a JSON object")
    if payload.get("schema") != COMPLETION_MARKER_SCHEMA:
        raise RuntimeError(f"unexpected completion marker schema: {payload.get('schema')!r}")
    status = str(payload.get("status", ""))
    if status == "running":
        return None
    if status not in {"success", "failure"}:
        raise RuntimeError(f"unexpected completion status: {status!r}")
    rotation = payload.get("final_rotation_rad")
    rotation_rad = None if rotation is None else float(rotation)
    if rotation_rad is not None and not np.isfinite(rotation_rad):
        raise RuntimeError("completion rotation is not finite")
    timestamp = payload.get("simulation_time_ns")
    timestamp_ns = None if timestamp is None else int(timestamp)
    metrics = payload.get("metrics")
    if metrics is not None and not isinstance(metrics, dict):
        raise RuntimeError("completion metrics must be a JSON object")
    return CompletionResult(
        status=status,
        final_rotation_rad=rotation_rad,
        simulation_time_ns=timestamp_ns,
        error=None if payload.get("error") is None else str(payload.get("error")),
        metrics=metrics,
    )
