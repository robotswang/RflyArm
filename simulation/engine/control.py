"""ROS-independent simulation controls, applied at physics step boundaries."""

from __future__ import annotations

import json
import math
import time


DEFAULTS = {
    "seed": 0,
    "control_mode": "internal",
    "wind_mps": [0.0, 0.0, 0.0],
    "external_force_n": [0.0, 0.0, 0.0],
    "battery_scale": 1.0,
    "imu_noise_std": 0.0,
    "gnss_noise_m": 0.0,
    "sensor_delay_ms": 0,
    "imu_enabled": True,
    "gnss_enabled": True,
    "initial_pose": None,
    "target_offset_m": [0.0, 0.0, 0.0],
    "mass_scale": 1.0,
    "inertia_scale": 1.0,
    "bulb_mass_kg": 0.1,
    "friction_scale": 1.0,
    "light_scale": 1.0,
}
RESET_FIELDS = {
    "initial_pose", "target_offset_m", "mass_scale", "inertia_scale",
    "bulb_mass_kg", "friction_scale", "light_scale",
}


def _number(value, lower, upper):
    return type(value) in (int, float) and lower <= value <= upper


def _vector(value, length, limit):
    return (isinstance(value, list) and len(value) == length
            and all(_number(x, -limit, limit) for x in value))


def _valid(key, value):
    if key == "seed":
        return type(value) is int and 0 <= value < 2**32
    if key == "sensor_delay_ms":
        return type(value) is int and 0 <= value <= 2000
    if key in ("imu_enabled", "gnss_enabled"):
        return type(value) is bool
    if key == "control_mode":
        return value in ("internal", "wrench")
    if key == "initial_pose":
        return value is None or (
            _vector(value, 7, 100) and value[2] >= 0
            and math.isclose(math.hypot(*value[3:]), 1.0, abs_tol=1e-5)
        )
    if key in ("target_offset_m", "wind_mps", "external_force_n"):
        return _vector(value, 3, 10 if key == "target_offset_m" else 100)
    bounds = {
        "battery_scale": (0.01, 1), "mass_scale": (0.1, 10),
        "inertia_scale": (0.1, 10), "friction_scale": (0, 10),
        "bulb_mass_kg": (0.001, 10), "light_scale": (0, 100),
        "imu_noise_std": (0, 100), "gnss_noise_m": (0, 1000),
    }
    return key in bounds and _number(value, *bounds[key])


class InvalidCommand(ValueError):
    pass


class SimulationControl:
    """Single writer driven by the synchronous ROS executor in the physics loop."""

    def __init__(self, dt, scenario, notify, configure, reset):
        self.dt = dt
        self.scenario = scenario
        self.notify = notify
        self.configure = configure
        self.reset = reset
        self.config = DEFAULTS.copy()
        self.pending = {}
        self.paused = False
        self.remaining = 0
        self.step_id = self.episode_id = self.total_steps = 0
        self.next_status = 0.0
        self.fault = None
        self.stepping_id = None
        self.last = (None, "ready", None)

    @property
    def sim_time_ns(self):
        return round(self.total_steps * self.dt * 1e9)

    @property
    def can_advance(self):
        return not self.paused or self.remaining > 0

    def _report(self, request_id, result, error=None):
        self.last = (request_id, result, error)
        self.heartbeat(force=True)

    def heartbeat(self, force=False):
        now = time.monotonic()
        if force or now >= self.next_status:
            request_id, result, error = self.last
            self.notify(dict(
                request_id=request_id, result=result, error=error, fault=self.fault,
                state="stepping" if self.remaining else "paused" if self.paused else "running",
                scenario=self.scenario, episode_id=self.episode_id, step=self.step_id,
                sim_time_ns=self.sim_time_ns, dt=self.dt, remaining=self.remaining,
                config=self.config, pending=self.pending,
            ))
            self.next_status = now + 0.5

    def receive(self, channel, text):
        request_id = None
        try:
            if len(text) > 4096:
                raise InvalidCommand("message too long")
            msg = json.loads(text)
            if not isinstance(msg, dict):
                raise InvalidCommand("expected a JSON object")
            rid = msg.pop("request_id", None)
            if rid is not None and (not isinstance(rid, str) or len(rid) > 128):
                raise InvalidCommand("invalid request_id")
            request_id = rid
            episode = msg.pop("episode_id", self.episode_id)
            if type(episode) is not int or episode != self.episode_id:
                raise InvalidCommand("stale or invalid episode_id")
            if self.remaining and (channel != "command" or msg.get("action") != "pause"):
                raise InvalidCommand("step in progress")
            if channel == "config":
                if not msg:
                    raise InvalidCommand("empty config")
                for key, value in msg.items():
                    if not _valid(key, value):
                        raise InvalidCommand(f"unknown field or invalid value: {key}")
                active = {**self.config, **{k: v for k, v in msg.items() if k not in RESET_FIELDS}}
                staged = {**self.pending, **{k: v for k, v in msg.items() if k in RESET_FIELDS}}
                if active != self.config:
                    self.configure(active)
                self.config = active
                self.pending = {k: v for k, v in staged.items() if v != active[k]}
            else:
                action = msg.pop("action", None)
                count = msg.pop("steps", 1) if action == "step" else None
                if msg or action not in ("pause", "resume", "reset", "step"):
                    raise InvalidCommand("unknown command or extra field")
                if action in ("resume", "step") and self.fault:
                    raise InvalidCommand("reset required after a simulator error")
                if action == "step":
                    if not self.paused or type(count) is not int or not 1 <= count <= 10000:
                        raise InvalidCommand("step requires paused state and 1..10000 steps")
                    self.stepping_id = request_id
                    self.remaining = count
                    self._report(request_id, "accepted")
                    return
                self.paused = action != "resume"
                self.remaining = 0
                if action == "reset":
                    config = {**self.config, **self.pending}
                    self.reset(config, self.episode_id + 1, self.sim_time_ns)
                    self.config, self.pending = config, {}
                    self.episode_id += 1
                    self.step_id = 0
                    self.fault = None
        except (InvalidCommand, json.JSONDecodeError, RecursionError) as exc:
            self._report(request_id, "rejected", str(exc))
            return
        except Exception as exc:
            self.paused, self.remaining = True, 0
            self.fault = str(exc)[:500] or type(exc).__name__
            self._report(request_id, "failed", self.fault)
            return
        self._report(request_id, "applied")

    def count_step(self):
        self.step_id += 1
        self.total_steps += 1
        if self.remaining:
            self.remaining -= 1
            return self.remaining == 0
        return False

    def after_publish(self, finished):
        if finished:
            self._report(self.stepping_id, "applied")
        else:
            self.heartbeat()
