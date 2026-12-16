# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""USD spawners for the free-flight RFlyArm bulb-removal scene."""

from __future__ import annotations

import isaaclab.sim as sim_utils

from learning.rl_common import spawners as shared

RFLYARM_MAX_JOINT_VELOCITY_RAD_S = shared.RFLYARM_MAX_JOINT_VELOCITY_RAD_S
RFLYARM_JOINT_ARMATURE = shared.RFLYARM_JOINT_ARMATURE
BULB_MASS_KG = shared.BULB_MASS_KG
BULB_JOINT_NAME = shared.BULB_JOINT_NAME


def spawn_rflyarm(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn RFlyArm with a dynamic root and stable arm-joint settings."""
    return shared.spawn_rflyarm(
        prim_path, cfg, translation, orientation, free_flight=True, **kwargs
    )


def spawn_ceiling_bulb(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the socket/bulb asset and author its passive screw articulation."""
    return shared.spawn_ceiling_bulb(
        prim_path, cfg, translation, orientation, free_flight=True, **kwargs
    )


__all__ = [
    "BULB_JOINT_NAME",
    "BULB_MASS_KG",
    "RFLYARM_JOINT_ARMATURE",
    "RFLYARM_MAX_JOINT_VELOCITY_RAD_S",
    "spawn_ceiling_bulb",
    "spawn_rflyarm",
]
