"""Start the Chapter 7 standard scene with an interactive Isaac Sim viewport."""

import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from rflyarm.launch.bootstrap import bootstrap_isaac
from rflyarm.launch.isaac import run_kit


def run_viewer(app):
    from isaaclab.cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE
    from isaaclab.sim import SimulationContext

    from simulation.config import FLIGHT_TARGET_XY, TAKEOFF_ALTITUDE_M
    from simulation.engine.profile import RuntimeProfile
    from simulation.engine.runtime import run_scene
    from simulation.engine.scene import build_scene

    # Kit queries the environment root on the first reset. The single RflyArm
    # scene authors all bodies under /World/layout, leaving that root absent.
    stage = SimulationContext.instance().stage
    env_path = DEFAULT_ENV_TEMPLATE.format(0)
    if not stage.GetPrimAtPath(env_path).IsValid():
        stage.DefinePrim(env_path, "Xform")

    profile = RuntimeProfile(target_xyzyaw=(*FLIGHT_TARGET_XY, TAKEOFF_ALTITUDE_M, 0.0),
                             cameras=False, lidar=False)
    sim, scene, bulb, lock = build_scene(profile)
    if "RFLYARM_CH07_VIEW" in os.environ:
        eye, target = json.loads(os.environ["RFLYARM_CH07_VIEW"])
        sim.set_camera_view(eye=tuple(eye), target=tuple(target))
    elif "RFLYARM_CH07_ARM_POSITION" in os.environ:
        x, y, z = json.loads(os.environ["RFLYARM_CH07_ARM_POSITION"])
        sim.set_camera_view(eye=(x + 1.6, y - 1.4, z + 0.1), target=(x, y + 0.1, z + 0.25))
    else:
        sim.set_camera_view(eye=(2.8, -3.0, 2.1), target=(0.0, 0.0, 1.1))
    run_scene(app, sim, scene, bulb, lock, profile)


if __name__ == "__main__":
    bootstrap_isaac(__file__)
    from simulation.config import DEVICE

    run_kit(run_viewer, visualizer=["kit"], device=DEVICE, enable_cameras=False)
