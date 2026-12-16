"""Airborne hover settings for the shared Isaac Lab runtime."""

from __future__ import annotations

import json
import math
import os

from simulation.engine.profile import FlightTuning, RuntimeProfile
from simulation.engine.runtime import launch, run_scene
from bulb_removal_hover_il.hover_control import (
    HOVER_PLATFORM_NOMINAL_POSITION,
    HoverArmSpeedConfig,
    resolve_hover_arm_speed_config,
)


INITIAL_AIRBORNE_POSE_ENV = "RFLYARM_INITIAL_AIRBORNE_POSE"
DEFAULT_AIRBORNE_POSE = (*HOVER_PLATFORM_NOMINAL_POSITION, 0.0, 0.0, 0.0, 1.0)
HOVER_POSITION_GAINS = (0.8, 0.8, 1.8)
HOVER_VELOCITY_GAINS = (4.0, 4.0, 5.0)
HOVER_MAX_UPWARD_ACCELERATION_M_S2 = 4.5
HOVER_MAX_DOWNWARD_ACCELERATION_M_S2 = 3.5
HOVER_MAX_YAW_TORQUE_N_M = 1.0
# The hover IL recorder synchronizes five streams by exact simulation stamp.
# Keep enough DDS history to absorb a brief image-copy or Python callback
# stall without dropping a source frame.  The fixed-platform runtime keeps
# the shared defaults by leaving these bridge arguments unset.
HOVER_SYNC_STATE_QUEUE_DEPTH = 128
HOVER_CAMERA_QUEUE_DEPTH = 32
# Camera sensor timestamps are float32 internally in Isaac Lab.  Accumulating
# a 20 ms period there eventually slips to a 24 ms update (after a few seconds),
# which cannot satisfy the recorder's exact 50 Hz source-clock contract.  Hover
# uses lazy sensor updates and explicitly renders both cameras on the integer
# physics/render cadence instead.
HOVER_CAMERA_UPDATE_PERIOD_S = 0.0


def _initial_airborne_pose_from_environment(environment=None) -> tuple[float, ...] | None:
    """Decode an optional pose at which the vehicle starts already airborne."""

    environment = os.environ if environment is None else environment
    raw = environment.get(INITIAL_AIRBORNE_POSE_ENV)
    if raw is None or not str(raw).strip():
        return None
    try:
        payload = json.loads(str(raw))
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"{INITIAL_AIRBORNE_POSE_ENV} must be a JSON pose object"
        ) from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"{INITIAL_AIRBORNE_POSE_ENV} must be a JSON object")

    position_payload = payload.get("position")
    orientation_payload = payload.get("orientation")
    if not isinstance(position_payload, dict) or not isinstance(orientation_payload, dict):
        raise RuntimeError(
            f"{INITIAL_AIRBORNE_POSE_ENV} requires position and orientation objects"
        )
    try:
        position = tuple(float(position_payload[name]) for name in ("x", "y", "z"))
        quaternion = tuple(
            float(orientation_payload[name]) for name in ("x", "y", "z", "w")
        )
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise RuntimeError(
            f"{INITIAL_AIRBORNE_POSE_ENV} position/orientation values must be numeric"
        ) from error
    if not all(math.isfinite(value) for value in (*position, *quaternion)):
        raise RuntimeError(f"{INITIAL_AIRBORNE_POSE_ENV} values must be finite")

    quaternion_norm = math.sqrt(sum(value * value for value in quaternion))
    if not math.isfinite(quaternion_norm) or quaternion_norm < 1.0e-8:
        raise RuntimeError(
            f"{INITIAL_AIRBORNE_POSE_ENV} orientation must be a non-zero quaternion"
        )
    normalized_quaternion = tuple(value / quaternion_norm for value in quaternion)
    return (*position, *normalized_quaternion)


def _yaw_from_xyzw(quaternion: tuple[float, ...]) -> float:
    """Return the yaw represented by a normalized ``xyzw`` quaternion."""

    x, y, z, w = quaternion
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def _profile(
    initial_airborne_pose: tuple[float, ...] | None = None,
    hover_arm_speed: HoverArmSpeedConfig | None = None,
) -> RuntimeProfile:
    pose = DEFAULT_AIRBORNE_POSE if initial_airborne_pose is None else initial_airborne_pose
    speed = hover_arm_speed if hover_arm_speed is not None else resolve_hover_arm_speed_config()
    return RuntimeProfile(
        target_xyzyaw=(*pose[:3], _yaw_from_xyzw(pose[3:])),
        initial_pose=pose,
        airborne=True,
        flight_tuning=FlightTuning(
            position_gains=HOVER_POSITION_GAINS,
            velocity_gains=HOVER_VELOCITY_GAINS,
            max_upward_acceleration=HOVER_MAX_UPWARD_ACCELERATION_M_S2,
            max_downward_acceleration=HOVER_MAX_DOWNWARD_ACCELERATION_M_S2,
            max_yaw_torque=HOVER_MAX_YAW_TORQUE_N_M,
        ),
        arm_command_speed_rad_s=speed.command_speed_rad_s,
        arm_physics_speed_rad_s=speed.physics_speed_rad_s,
        cameras=True,
        camera_markers=False,
        camera_update_period_s=HOVER_CAMERA_UPDATE_PERIOD_S,
        synchronized_state_queue_depth=HOVER_SYNC_STATE_QUEUE_DEPTH,
        camera_queue_depth=HOVER_CAMERA_QUEUE_DEPTH,
        camera_reliability="reliable",
        lidar=False,
    )


def run_simulator(
    simulation_app,
    sim,
    scene,
    ceiling_bulb,
    initial_airborne_pose: tuple[float, ...] | None = None,
    hover_arm_speed: HoverArmSpeedConfig | None = None,
) -> None:
    """Run an already initialized airborne scene without a platform lock."""

    profile = _profile(initial_airborne_pose, hover_arm_speed)
    run_scene(simulation_app, sim, scene, ceiling_bulb, None, profile)


def main(simulation_app) -> None:
    launch(simulation_app, _profile(_initial_airborne_pose_from_environment()))
