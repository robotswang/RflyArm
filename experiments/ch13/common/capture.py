"""Rebuild the small, labelled RTX dataset for both Chapter 13 experiments."""
from pathlib import Path
import sys
import math
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from rflyarm.launch.bootstrap import bootstrap_isaac
from rflyarm.launch.isaac import run_kit


def capture(app):
    import numpy as np
    from PIL import Image
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom, UsdLux
    from isaaclab.sim import SimulationContext

    stage = SimulationContext.instance().stage
    # Use the actual lamp components separately, without simulating motion.
    lamp = (ROOT / "Collected_World/SubUSDs/target_bulb.usd").as_posix()
    for name, x, z in [("Bulb", -1., .184), ("Socket", 0., .04)]:
        part = UsdGeom.Xform.Define(stage, "/World/" + name)
        part.AddTranslateOp().Set(Gf.Vec3d(x, 0., z))
        stage.DefinePrim("/World/" + name + "/Object").GetReferences().AddReference(
            lamp, "/TargetBulb/" + name)
    # This chapter's non-interacting switch is an extra visual target.
    plate = UsdGeom.Cube.Define(stage, "/World/SwitchPlate")
    plate.CreateSizeAttr(1.)
    plate.AddTranslateOp().Set(Gf.Vec3d(1., .012, 0.))
    plate.AddScaleOp().Set(Gf.Vec3f(.135, .02, .135))
    plate.CreateDisplayColorAttr([(0.7, .74, .76)])
    button = UsdGeom.Cylinder.Define(stage, "/World/Switch")
    button.CreateAxisAttr("Y")
    button.CreateRadiusAttr(.048)
    button.CreateHeightAttr(.035)
    button.AddTranslateOp().Set(Gf.Vec3d(1., -.013, 0.))
    button.CreateDisplayColorAttr([(.7, .05, .01)])
    bg = UsdGeom.Cube.Define(stage, "/World/Backdrop")
    bg.CreateSizeAttr(1.)
    bg.AddTranslateOp().Set(Gf.Vec3d(0., .26, 0.))
    bg.AddScaleOp().Set(Gf.Vec3f(4., .03, 3.))
    color = bg.CreateDisplayColorAttr()
    light = UsdLux.DomeLight.Define(stage, "/World/Sky")
    light.CreateIntensityAttr(380.)
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    sun.AddRotateXYZOp().Set(Gf.Vec3f(48., -22., 0.))
    camera = UsdGeom.Camera.Define(stage, "/World/SampleCamera")
    camera.CreateFocalLengthAttr(26.)
    camera.CreateHorizontalApertureAttr(20.8)
    camera.CreateVerticalApertureAttr(20.8)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 4.))
    transform = camera.AddTransformOp()
    side = 160
    canvas = Image.new("RGB", (side * 6, side * 9))
    product = rep.create.render_product(str(camera.GetPath()), (side, side))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    rep.orchestrator.set_capture_on_play(False)
    rng = np.random.default_rng(1301)
    for i in range(18):
        # Hold out two oblique ranges. Class-independent lighting and background.
        angle = math.radians((-15 + 6 * i) if i < 6 else (1 if i % 2 else -1) * (19 + 4 * ((i-6)//2)))
        color.Set([Gf.Vec3f(*map(float, rng.uniform(.15, .72, 3)))])
        sun.CreateIntensityAttr(float(rng.uniform(800, 1900)))
        for label, (x, distance) in enumerate([(-1., .35), (0., .26), (1., .29)]):
            d = float(distance * rng.uniform(.92, 1.18))
            at = Gf.Vec3d(x, 0., 0.)
            eye = Gf.Vec3d(x+d*math.sin(angle), -d*math.cos(angle), d*float(rng.uniform(-.28,.33)))
            transform.Set(Gf.Matrix4d().SetLookAt(eye, at, Gf.Vec3d(0.,0.,1.)).GetInverse())
            for _ in range(30 if i == 0 and label == 0 else 8):
                app.update()
            pixels = np.asarray(rgb.get_data())[:, :, :3].copy()
            if pixels.shape != (side, side, 3) or pixels.std() < 2:
                raise RuntimeError(f"Invalid RTX sample {i}/{label}")
            canvas.paste(Image.fromarray(pixels), (side*(i%6), side*(3*label+i//6)))
    rgb.detach()
    product.destroy()
    canvas.save(Path(__file__).with_name("targets.jpg"), quality=94, subsampling=0)
    print("Captured 54 isolated views in Isaac Sim", flush=True)


if __name__ == "__main__":
    bootstrap_isaac(__file__)
    from simulation.config import DEVICE
    run_kit(capture, visualizer=["none"], device=DEVICE, enable_cameras=True)
