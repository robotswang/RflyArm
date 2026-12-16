"""Kit must be initialized before importing simulation/PhysX modules."""

import sys


def run_kit(runtime, *, visualizer, device, enable_cameras, kit_args=""):
    from isaaclab.app import AppLauncher

    options = dict(
        visualizer=visualizer, visualizer_explicit=True, enable_cameras=enable_cameras, device=device
    )
    if kit_args:
        options["kit_args"] = kit_args
    launcher = AppLauncher(options)
    try:
        runtime(launcher.app)
    except Exception as exc:
        print(f"[Rflyarm] fatal error: {exc}", file=sys.stderr)
        raise
    finally:
        launcher.app.close()
