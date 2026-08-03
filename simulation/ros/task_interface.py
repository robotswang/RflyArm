"""Queued task-command decoding, execution, and aggregate task state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from threading import Lock


@dataclass(frozen=True, slots=True)
class TaskCommandFailure:
    """One queued command that failed on the simulator physics thread."""

    command: dict
    error: Exception


class TaskInterface:
    """Handle the two commands needed by the bulb-removal demonstration."""

    def __init__(
        self,
        flight_controller,
        request_takeoff=None,
        takeoff_enabled=None,
        ceiling_bulb=None,
    ) -> None:
        self.flight = flight_controller
        self.request_takeoff = request_takeoff
        self.takeoff_enabled = takeoff_enabled
        self.ceiling_bulb = ceiling_bulb
        self._command_queue = deque()
        self._command_queue_lock = Lock()

    @staticmethod
    def decode_command(raw: str) -> dict:
        """Validate and normalize one ``/task/command`` JSON payload."""

        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("task command must contain a non-empty JSON object")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("task command JSON must be an object")
        action = payload.get("action")
        if action == "takeoff":
            return {"action": action}
        if action == "platform_lock":
            enabled = payload.get("enabled")
            if not isinstance(enabled, bool):
                raise ValueError(
                    "platform_lock command requires boolean 'enabled'"
                )
            return {"action": action, "enabled": enabled}
        raise ValueError(
            "task command action must be 'takeoff' or 'platform_lock'"
        )

    def enqueue(self, raw: str) -> dict:
        """Validate a callback payload, then queue it for the physics thread."""

        command = self.decode_command(raw)
        with self._command_queue_lock:
            self._command_queue.append(command)
        return command

    def _execute(self, command: dict) -> None:
        action = command["action"]
        if action == "takeoff":
            if self.request_takeoff is None:
                raise RuntimeError("takeoff task command is unavailable")
            self.request_takeoff()
            return
        if action == "platform_lock":
            if bool(command["enabled"]):
                self.flight.lock_platform()
            else:
                self.flight.unlock_platform()
            return
        raise ValueError(f"unknown task command: {action}")

    def process_pending(
        self,
    ) -> tuple[int, list[TaskCommandFailure]]:
        """Apply all queued commands and report failures without stopping sim."""

        with self._command_queue_lock:
            if not self._command_queue:
                return 0, []
            commands = list(self._command_queue)
            self._command_queue.clear()
        processed = 0
        failures = []
        for command in commands:
            try:
                self._execute(command)
                processed += 1
            except Exception as exc:
                failures.append(TaskCommandFailure(command=command, error=exc))
        return processed, failures

    @staticmethod
    def _finite_float_or_none(value) -> float | None:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if math.isfinite(numeric) else None

    @classmethod
    def _pose_or_none(cls, value) -> list[float] | None:
        if value is None:
            return None
        try:
            values = [cls._finite_float_or_none(component) for component in value]
        except TypeError:
            return None
        if len(values) != 7 or any(component is None for component in values):
            return None
        return [float(component) for component in values]

    @staticmethod
    def _read_optional_attribute(instance, name: str):
        """Read optional telemetry without allowing it to stop simulation."""

        try:
            return getattr(instance, name)
        except Exception:
            return None

    def state_payload(self) -> dict:
        """Build the aggregate JSON-compatible state for ``/task/state``."""

        payload = {
            "takeoff_enabled": self.is_takeoff_enabled(),
            "platform_locked": bool(
                getattr(self.flight, "platform_locked", False)
            ),
            "bulb_state": None,
            "progress_deg": None,
            "distance_m": None,
            "bulb_pose": None,
            "initial_bulb_pose": None,
        }
        if self.ceiling_bulb is None:
            return payload

        progress = self._read_optional_attribute(self.ceiling_bulb, "progress")
        state = (
            self._read_optional_attribute(progress, "state")
            if progress is not None
            else None
        )
        if state is not None:
            payload["bulb_state"] = str(getattr(state, "value", state))
        if progress is not None:
            payload["progress_deg"] = self._finite_float_or_none(
                self._read_optional_attribute(progress, "logical_angle_deg")
            )
        payload["distance_m"] = self._finite_float_or_none(
            self._read_optional_attribute(self.ceiling_bulb, "separation_m")
        )
        payload["bulb_pose"] = self._pose_or_none(
            self._read_optional_attribute(
                self.ceiling_bulb,
                "current_root_pose_xyzw",
            )
        )
        payload["initial_bulb_pose"] = self._pose_or_none(
            self._read_optional_attribute(
                self.ceiling_bulb,
                "initial_root_pose_xyzw",
            )
        )
        return payload

    def is_takeoff_enabled(self) -> bool:
        """Return whether the initial hold has been released for flight."""

        if self.takeoff_enabled is None:
            return False
        try:
            return bool(self.takeoff_enabled())
        except Exception:
            return False


__all__ = ["TaskCommandFailure", "TaskInterface"]
