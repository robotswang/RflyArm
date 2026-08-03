"""Pure angle math and state tracking for the ceiling screw mechanism."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


RELEASE_STROKE_DEG = 180.0
UNLOCK_TOLERANCE_DEG = 5.0
LOCKED_TOLERANCE_DEG = 1.0


class CeilingBulbState(str, Enum):
    """Discrete states of the ceiling bulb's virtual screw engagement."""

    LOCKED = "LOCKED"
    UNSCREWING = "UNSCREWING"
    UNLOCKED = "UNLOCKED"


def wrap_to_pi(angle_rad: float) -> float:
    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def relative_twist_z(socket_xyzw, bulb_xyzw) -> float:
    """Return the wrapped bulb rotation about the socket's local Z axis."""

    sx, sy, sz, sw = (float(value) for value in socket_xyzw)
    bx, by, bz, bw = (float(value) for value in bulb_xyzw)
    cx, cy, cz, cw = -sx, -sy, -sz, sw
    relative_z = cw * bz + cx * by - cy * bx + cz * bw
    relative_w = cw * bw - cx * bx - cy * by - cz * bz
    return wrap_to_pi(2.0 * math.atan2(relative_z, relative_w))


@dataclass
class CeilingBulbProgress:
    """Track physical removal from 180 degrees locked toward 0 unlocked."""

    release_stroke_deg: float = RELEASE_STROKE_DEG
    unlock_tolerance_deg: float = UNLOCK_TOLERANCE_DEG
    locked_tolerance_deg: float = LOCKED_TOLERANCE_DEG

    def __post_init__(self) -> None:
        if not 0.0 < self.release_stroke_deg < 360.0:
            raise ValueError("release_stroke_deg must be between 0 and 360 degrees")
        if not 0.0 <= self.unlock_tolerance_deg < self.release_stroke_deg:
            raise ValueError("unlock_tolerance_deg must be smaller than release_stroke_deg")
        if not 0.0 <= self.locked_tolerance_deg < self.release_stroke_deg:
            raise ValueError("locked_tolerance_deg must be smaller than release_stroke_deg")
        self._release_stroke_rad = math.radians(self.release_stroke_deg)
        self._unlock_tolerance_rad = math.radians(self.unlock_tolerance_deg)
        self._locked_tolerance_rad = math.radians(self.locked_tolerance_deg)
        self.reset(0.0)

    def reset(self, wrapped_angle_rad: float) -> None:
        self.previous_wrapped_angle_rad = wrap_to_pi(wrapped_angle_rad)
        self.loosened_angle_rad = 0.0
        self.state = CeilingBulbState.LOCKED

    @property
    def remaining_angle_deg(self) -> float:
        return math.degrees(max(0.0, self._release_stroke_rad - self.loosened_angle_rad))

    @property
    def loosened_angle_deg(self) -> float:
        return math.degrees(self.loosened_angle_rad)

    @property
    def logical_angle_deg(self) -> float:
        return self.release_stroke_deg - self.loosened_angle_deg

    def update(self, wrapped_angle_rad: float) -> CeilingBulbState:
        if self.state is CeilingBulbState.UNLOCKED:
            return self.state

        wrapped_angle_rad = wrap_to_pi(wrapped_angle_rad)
        delta = wrap_to_pi(wrapped_angle_rad - self.previous_wrapped_angle_rad)
        self.previous_wrapped_angle_rad = wrapped_angle_rad
        candidate = self.loosened_angle_rad - delta
        self.loosened_angle_rad = min(
            self._release_stroke_rad,
            max(0.0, candidate),
        )
        remaining = self._release_stroke_rad - self.loosened_angle_rad
        if remaining <= self._unlock_tolerance_rad:
            self.state = CeilingBulbState.UNLOCKED
        elif self.loosened_angle_rad <= self._locked_tolerance_rad:
            self.state = CeilingBulbState.LOCKED
        else:
            self.state = CeilingBulbState.UNSCREWING
        return self.state


__all__ = [
    "CeilingBulbProgress",
    "CeilingBulbState",
    "LOCKED_TOLERANCE_DEG",
    "RELEASE_STROKE_DEG",
    "UNLOCK_TOLERANCE_DEG",
    "relative_twist_z",
    "wrap_to_pi",
]
