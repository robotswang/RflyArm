"""Reset one Isaac Lab scene without rebuilding Kit, DDS or RTX writers."""

from __future__ import annotations

from simulation.engine.scene import reset_joints, reset_root


def _copy(value):
    return getattr(value, "torch", value).clone()


def _pose(asset):
    return _copy(asset.data.root_pose_w)[0].tolist()


def mount_socket(stage):
    """Use a world constraint since GPU PhysX lacks movable kinematic targets."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    from simulation.world.ceiling_bulb import CEILING_SOCKET_PATH

    prim = stage.GetPrimAtPath(CEILING_SOCKET_PATH)
    world = UsdGeom.XformCache().GetLocalToWorldTransform(prim).RemoveScaleShear()
    UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Set(False)
    mount = UsdPhysics.FixedJoint.Define(stage, "/World/ceiling_mount")
    mount.CreateBody1Rel().SetTargets([Sdf.Path(CEILING_SOCKET_PATH)])
    mount.CreateLocalPos0Attr().Set(Gf.Vec3f(world.ExtractTranslation()))
    mount.CreateLocalRot0Attr().Set(Gf.Quatf(world.ExtractRotationQuat().GetNormalized()))
    mount.CreateExcludeFromArticulationAttr(True)
    mount.CreateJointEnabledAttr(True)


class SceneReset:
    def __init__(self, sim, scene, vehicle, profile, bulb, platform_joint):
        from pxr import UsdLux

        self.scene, self.vehicle, self.profile = scene, vehicle, profile
        self.dt = sim.get_physics_dt()
        self.bulb, self.lock = bulb, platform_joint
        self.start = profile.initial_pose or _pose(vehicle.robot)
        self.assets = [scene["ceiling_socket"], scene["ceiling_bulb"]]
        self.poses = [_pose(asset) for asset in self.assets]
        self.lights = []
        for prim in sim.stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI):
                attr = UsdLux.LightAPI(prim).GetIntensityAttr()
                if attr.Get() is not None:
                    self.lights.append((attr, attr.Get()))
        from pxr import UsdPhysics

        self.mount = UsdPhysics.FixedJoint.Get(sim.stage, "/World/ceiling_mount")
        self.materials = []
        self.original = {}
        self.previous = {}

    def _properties(self, config):
        import warp as wp

        robot = self.vehicle.robot
        bulb = self.bulb.bulb
        if config["light_scale"] != 1 and not self.lights:
            raise RuntimeError("no editable light in this scene")
        for asset, field, prop, default in (
            (robot, "mass_scale", "mass", 1.0),
            (robot, "inertia_scale", "inertia", 1.0),
            (bulb, "bulb_mass_kg", "mass", 0.1),
        ):
            if config[field] == self.previous.get(field, default):
                continue
            if field not in self.original:
                self.original[field] = _copy(getattr(asset.data, "body_" + prop))
            values = self.original[field] * (config[field] / default)
            if prop == "mass":
                asset.set_masses_index(masses=values.reshape(1, -1))
            else:
                asset.set_inertias_index(inertias=values.reshape(1, -1, 9))
            self.previous[field] = config[field]

        scale = config["friction_scale"]
        if scale != self.previous.get("friction_scale", 1):
            if not self.materials:
                self.materials = [
                    (obj.root_view, wp.to_torch(obj.root_view.get_material_properties()).clone())
                    for obj in (robot, bulb)
                ]
            indices = wp.zeros(1, dtype=wp.int32, device="cpu")
            for view, original in self.materials:
                values = original.clone()
                values[..., :2] *= scale
                view.set_material_properties(wp.from_torch(values.contiguous()), indices)
            self.previous["friction_scale"] = scale

        scale = config["light_scale"]
        if scale != self.previous.get("light_scale", 1):
            for attr, intensity in self.lights:
                attr.Set(intensity * scale)
            self.previous["light_scale"] = scale

    def restore(self, config):
        robot = self.vehicle.robot
        self._properties(config)
        if self.lock is not None:
            self.lock.GetJointEnabledAttr().Set(False)
        self.bulb.joint.GetJointEnabledAttr().Set(False)
        robot.reset()
        reset_joints(robot)
        reset_root(robot, config["initial_pose"] or self.start)
        from pxr import Gf

        self.mount.GetJointEnabledAttr().Set(False)
        for asset, start in zip(self.assets, self.poses):
            asset.reset()
            pose = start.copy()
            pose[:3] = [a + b for a, b in zip(start, config["target_offset_m"])]
            reset_root(asset, pose)
            if asset is self.bulb.socket:
                self.mount.GetLocalPos0Attr().Set(Gf.Vec3f(*pose[:3]))
        self.mount.GetJointEnabledAttr().Set(True)
        self.scene.update(0.0)
        self.bulb.reset()
        self.vehicle.reset(self.dt, self.profile, self.lock)
