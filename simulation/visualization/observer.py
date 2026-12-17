"""Optional offscreen chase camera for the local experiment console.

Kit needs offscreen rendering enabled even with RGB-D and lidar disabled.
The console provides a private directory for the single replaceable image.
"""

from pathlib import Path
import time


PREVIEW_HZ = 12


def framing(pose):
    """Look down on the vehicle near the floor and up at it near the ceiling."""
    x, y, z = pose[:3]
    height = min(0.87, max(-0.55, 7.5 - z))
    return (x + 2.3, y - 1.75, z + height), (x, y + 0.03, z + 0.17)


class Observer:
    """A private render product, independent of the public RGB-D streams."""

    def __init__(self, stage, path):
        import omni.replicator.core as rep
        from isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils import (
            ensure_isaac_rtx_render_update,
            ensure_rtx_hydra_engine_attached,
        )
        from pxr import Gf, UsdGeom

        ensure_rtx_hydra_engine_attached()
        self.pump = ensure_isaac_rtx_render_update
        self.destination = Path(path)
        self.deadline = 0.0
        self.gf = Gf
        camera = UsdGeom.Camera.Define(stage, "/World/RflyarmObserver")
        camera.CreateFocalLengthAttr(23.0)
        camera.CreateHorizontalApertureAttr(21.0)
        camera.CreateVerticalApertureAttr(21.0 * 9 / 16)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.04, 80.0))
        self.transform = camera.AddTransformOp()
        self.product = rep.create.render_product(
            str(camera.GetPath()), resolution=(1152, 648), name="RflyarmObserver"
        )
        try:
            self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            self.rgb.attach(self.product)
        except Exception:
            self.product.destroy()
            raise

    def update(self, pose):
        now = time.monotonic()
        if now < self.deadline:
            return
        self.deadline = now + 1 / PREVIEW_HZ
        eye, aim = framing(pose)
        view = self.gf.Matrix4d().SetLookAt(
            self.gf.Vec3d(*eye), self.gf.Vec3d(*aim), self.gf.Vec3d(0, 0, 1)
        )
        self.transform.Set(view.GetInverse())
        # Lab 3.1 excludes offscreen-only runs from is_rendering. Request a
        # frame explicitly; RTX still deduplicates calls for the same poses.
        self.pump(force=True)
        data = self.rgb.get_data()
        if data is not None and data.size:
            from PIL import Image

            tmp = self.destination.with_suffix(".part")
            Image.fromarray(data).convert("RGB").save(tmp, "JPEG", quality=88)
            tmp.replace(self.destination)

    def close(self):
        try:
            self.rgb.detach()
        finally:
            self.product.destroy()
