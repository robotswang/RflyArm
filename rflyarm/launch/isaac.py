"""Launch the single-vehicle runtime with Isaac Lab's Kit-backed PhysX backend."""

import os
import sys


def run_kit(runtime, *, visualizer, device, enable_cameras, kit_args=""):
    """Keep the callback API for the normal, fixed and airborne launchers.

    In Lab 3.1 the context manager resolves the visualizer and device on the
    supplied SimulationCfg. Its yielded value is the physics configuration.
    The manager owns both SimulationContext teardown and Kit shutdown.
    """
    from isaaclab.app import launch_simulation

    from simulation.engine.scene import simulation_config

    cfg = simulation_config(device)
    options = dict(
        visualizer=visualizer,
        device=device,
        enable_cameras=enable_cameras or bool(os.getenv("RFLYARM_AGENT_PREVIEW")),
        kit_args=kit_args,
    )
    with launch_simulation(cfg, options):
        import omni.kit.app
        from isaaclab.sim import SimulationContext

        # Reuse this exact resolved config, including the Kit viewport choice.
        SimulationContext(cfg)
        try:
            runtime(omni.kit.app.get_app())
        except Exception as exc:
            print(f"[Rflyarm] fatal error: {exc}", file=sys.stderr)
            raise
