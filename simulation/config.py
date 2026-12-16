"""Fixed runtime configuration for the public Rflyarm launcher."""

from __future__ import annotations

import os

from rflyarm.config import load_config

SETTINGS = load_config()


def cameras_enabled() -> bool:
    """Return whether runtime RGB-D sensors are enabled for this launch."""
    return SETTINGS.with_environment(os.environ).cameras


def lidar_enabled() -> bool:
    """Enable the flight-plate RTX lidar for normal launches."""
    return SETTINGS.with_environment(os.environ).lidar


def lidar_motion_bvh_enabled() -> bool:
    """Optional scan-exposure motion compensation; expensive on small GPUs."""
    return lidar_enabled() and SETTINGS.with_environment(os.environ).lidar_motion_bvh


LIDAR_KIT_ARGS = (
    "--/renderer/raytracingMotion/enabled=true "
    "--/renderer/raytracingMotion/enableHydraEngineMasking=true "
    "--/renderer/raytracingMotion/enabledForHydraEngines=0,1,2,3,4"
)

LIDAR_TIMING_KIT_ARGS = (
    "--/rtx/hydra/supportMultiTickRate=true "
    "--/rtx/rendering/perSensorTickTlas=true"
)


DEVICE = SETTINGS.device
PHYSICS_DT = 1.0 / SETTINGS.physics_hz
RENDER_INTERVAL = SETTINGS.physics_hz // SETTINGS.render_hz

FLIGHT_TARGET_XY = (0.0, 0.0)
TAKEOFF_ALTITUDE_M = 1.0

VIEW_EYE = (4.5, 4.5, 3.2)
VIEW_TARGET = (0.0, 0.0, 1.0)

CEILING_BULB_GRASP_RING_RADIUS_M = 0.01525
CEILING_BULB_GRASP_RING_LOCAL_Z_M = -0.059375
CEILING_BULB_GRASP_RING_AXIAL_WIDTH_M = 0.004
CEILING_BULB_GRASP_RING_SEGMENTS = 64
