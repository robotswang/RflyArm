"""World-fixed constraint used to hold and release the flight platform."""

from __future__ import annotations

import torch


PLATFORM_LOCK_BODY_PATH = "/World/layout/rflyarm/Geometry/world/flight_base"
PLATFORM_LOCK_JOINT_PATH = "/World/platform_lock_joint"


def authored_platform_body_pose(stage):
    """Return the composed USD pose of the flight-base rigid body."""

    from pxr import UsdGeom

    body_prim = stage.GetPrimAtPath(PLATFORM_LOCK_BODY_PATH)
    if not body_prim.IsValid():
        raise RuntimeError(
            f"Platform-lock rigid body not found: {PLATFORM_LOCK_BODY_PATH}"
        )
    body_world = UsdGeom.XformCache().GetLocalToWorldTransform(body_prim)
    body_world = body_world.RemoveScaleShear()
    position = body_world.ExtractTranslation()
    quaternion = body_world.ExtractRotationQuat().GetNormalized()
    imaginary = quaternion.GetImaginary()
    return (
        float(position[0]),
        float(position[1]),
        float(position[2]),
        float(imaginary[0]),
        float(imaginary[1]),
        float(imaginary[2]),
        float(quaternion.GetReal()),
    )


def define_platform_lock_joint(stage):
    """Create the disabled external fixed joint used to lock the platform."""

    from pxr import Gf, Sdf, UsdPhysics

    body_prim = stage.GetPrimAtPath(PLATFORM_LOCK_BODY_PATH)
    if not body_prim.IsValid():
        raise RuntimeError(
            f"Platform-lock rigid body not found: {PLATFORM_LOCK_BODY_PATH}"
        )
    if not body_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(
            f"Platform-lock target is not a rigid body: {PLATFORM_LOCK_BODY_PATH}"
        )

    pose = authored_platform_body_pose(stage)
    position = pose[:3]
    quaternion_x, quaternion_y, quaternion_z, quaternion_w = pose[3:]
    joint = UsdPhysics.FixedJoint.Define(stage, PLATFORM_LOCK_JOINT_PATH)
    joint.CreateBody1Rel().SetTargets([Sdf.Path(PLATFORM_LOCK_BODY_PATH)])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*(float(value) for value in position)))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot0Attr(
        Gf.Quatf(
            quaternion_w,
            Gf.Vec3f(quaternion_x, quaternion_y, quaternion_z),
        )
    )
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateCollisionEnabledAttr(False)
    joint.CreateExcludeFromArticulationAttr(True)
    joint.CreateJointEnabledAttr(False)
    return joint


class PlatformLock:
    """Own the PhysX fixed-joint lifecycle independently of the flight law."""

    def __init__(self, robot, joint) -> None:
        self.robot = robot
        self.joint = joint
        body_ids, body_names = robot.find_bodies(["flight_base"], preserve_order=True)
        if body_names != ["flight_base"]:
            raise RuntimeError(
                f"Expected one flight body named 'flight_base', got {body_names}"
            )
        self.body_id = body_ids[0]
        self._locked_body_pose = None

    def _to_torch(self, array) -> torch.Tensor:
        value = getattr(array, "torch", array)
        return (
            value.to(self.robot.device)
            if torch.is_tensor(value)
            else torch.as_tensor(value, device=self.robot.device)
        )

    def body_pose(self) -> torch.Tensor:
        return self._to_torch(
            self.robot.data.body_link_pose_w
        )[:, self.body_id].clone()

    @property
    def locked(self) -> bool:
        return self._locked_body_pose is not None

    @property
    def locked_body_pose(self) -> torch.Tensor | None:
        return self._locked_body_pose

    def lock(self) -> torch.Tensor:
        if self.locked:
            return self._locked_body_pose

        from pxr import Gf

        locked_pose = self.body_pose()
        self.joint.GetJointEnabledAttr().Set(False)
        values = locked_pose[0].detach().cpu().tolist()
        position = values[:3]
        quaternion = values[3:]
        self.joint.CreateLocalPos0Attr().Set(
            Gf.Vec3f(*(float(value) for value in position))
        )
        self.joint.CreateLocalRot0Attr().Set(
            Gf.Quatf(
                float(quaternion[3]),
                Gf.Vec3f(*(float(value) for value in quaternion[:3])),
            )
        )
        self.robot.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(
                (self.robot.num_instances, 6),
                device=self.robot.device,
                dtype=locked_pose.dtype,
            )
        )
        self.joint.GetJointEnabledAttr().Set(True)
        self._locked_body_pose = locked_pose
        return locked_pose

    def unlock(self) -> torch.Tensor:
        current_pose = self.body_pose()
        if self.locked:
            self.joint.GetJointEnabledAttr().Set(False)
            self._locked_body_pose = None
        return current_pose


__all__ = [
    "PLATFORM_LOCK_BODY_PATH",
    "PLATFORM_LOCK_JOINT_PATH",
    "PlatformLock",
    "authored_platform_body_pose",
    "define_platform_lock_joint",
]
