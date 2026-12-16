"""Conversions for the public remaining-angle feedback in /task/states."""

import math

from simulation.world.bulb_state import RELEASE_STROKE_DEG


def loosened_degrees(remaining_deg: float) -> float:
    """A locked bulb reports 180 degrees, a released bulb reports zero."""
    if not math.isfinite(remaining_deg):
        raise ValueError("non-finite bulb angle")
    return RELEASE_STROKE_DEG - min(RELEASE_STROKE_DEG, max(0.0, remaining_deg))
