"""USD/PhysX implementation of the ceiling bulb mechanism."""

from __future__ import annotations

import math

from simulation.world.bulb_state import (
    CeilingBulbProgress,
    CeilingBulbState,
    relative_twist_z,
    wrap_to_pi,
)


CEILING_BULB_ROOT_PATH = "/World/layout/target_bulb"
CEILING_SOCKET_PATH = f"{CEILING_BULB_ROOT_PATH}/Socket"
CEILING_BULB_PATH = f"{CEILING_BULB_ROOT_PATH}/Bulb"
CEILING_JOINT_PATH = f"{CEILING_BULB_ROOT_PATH}/ceiling_screw_joint"
CEILING_BULB_MASS_KG = 0.1
JOINT_LIMIT_DEG = 180.0


def define_ceiling_bulb_joint(stage, verify_velocity_deg_s: float | None = None):
    """Author the mass override and passive joint on the ceiling bulb instance."""

    from pxr import Gf, Sdf, UsdPhysics

    for prim_path in (CEILING_SOCKET_PATH, CEILING_BULB_PATH):
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise RuntimeError(f"Ceiling bulb rigid body not found: {prim_path}")
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"Ceiling bulb prim is not a rigid body: {prim_path}")

    bulb_prim = stage.GetPrimAtPath(CEILING_BULB_PATH)
    mass_api = (
        UsdPhysics.MassAPI(bulb_prim)
        if bulb_prim.HasAPI(UsdPhysics.MassAPI)
        else UsdPhysics.MassAPI.Apply(bulb_prim)
    )
    mass_api.CreateMassAttr().Set(CEILING_BULB_MASS_KG)
    authored_mass = mass_api.GetMassAttr().Get()
    if authored_mass is None or not math.isclose(
        float(authored_mass), CEILING_BULB_MASS_KG, abs_tol=1.0e-6
    ):
        raise RuntimeError(
            f"Failed to set ceiling bulb mass to {CEILING_BULB_MASS_KG:.3f} kg"
        )
    joint = UsdPhysics.RevoluteJoint.Define(stage, CEILING_JOINT_PATH)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(CEILING_SOCKET_PATH)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(CEILING_BULB_PATH)])
    joint.CreateAxisAttr(UsdPhysics.Tokens.z)
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    # Use the equivalent physical interval [-180, 0] because the assembled
    # socket/bulb frames start at physical zero. Software maps this to the
    # requested logical range 180 (locked) down to 0 (loose).
    joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLowerLimitAttr().Set(-180.0)
    joint.CreateUpperLimitAttr().Set(0.0)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr(UsdPhysics.Tokens.force)
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(1.0)
    drive.CreateMaxForceAttr(1000.0)
    drive.CreateTargetVelocityAttr(0.0)
    joint.CreateCollisionEnabledAttr(False)
    joint.CreateJointEnabledAttr(True)

    if verify_velocity_deg_s is not None:
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr(UsdPhysics.Tokens.force)
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(10.0)
        drive.CreateMaxForceAttr(100.0)
        drive.CreateTargetVelocityAttr(float(verify_velocity_deg_s))

    return joint


class CeilingBulbMechanism:
    """Observe physical rotation and release the bulb at the loose endpoint."""

    def __init__(self, joint, socket, bulb):
        self.joint = joint
        self.socket = socket
        self.bulb = bulb
        self.progress = CeilingBulbProgress()
        self._reported_state = None
        self._initial_root_pose_w = None
        self._last_wrapped_angle_rad = 0.0
        mass = bulb.data.body_mass
        mass = getattr(mass, "torch", mass)
        mass_kg = float(mass.reshape(-1)[0].item())
        if not math.isclose(mass_kg, CEILING_BULB_MASS_KG, abs_tol=1.0e-4):
            raise RuntimeError(
                "Ceiling bulb PhysX mass mismatch: "
                f"expected {CEILING_BULB_MASS_KG:.3f} kg, got {mass_kg:.3f} kg"
            )
        print(f"[Rflyarm][CEILING_BULB] mass={mass_kg:.3f} kg")

    @staticmethod
    def _quaternion_xyzw(rigid_object):
        value = rigid_object.data.root_quat_w
        value = getattr(value, "torch", value)
        value = value[0]
        if hasattr(value, "detach"):
            value = value.detach().cpu().tolist()
        return tuple(float(component) for component in value)

    def _wrapped_angle(self) -> float:
        self._last_wrapped_angle_rad = relative_twist_z(
            self._quaternion_xyzw(self.socket),
            self._quaternion_xyzw(self.bulb),
        )
        return self._last_wrapped_angle_rad

    @property
    def wrapped_angle_rad(self) -> float:
        """Return the most recently observed relative screw angle."""

        return self._last_wrapped_angle_rad

    @staticmethod
    def _position_xyz(rigid_object) -> tuple[float, float, float]:
        value = rigid_object.data.root_pos_w
        value = getattr(value, "torch", value)
        value = value[0]
        if hasattr(value, "detach"):
            value = value.detach().cpu().tolist()
        return tuple(float(component) for component in value)

    @property
    def separation_m(self) -> float:
        socket_position = self._position_xyz(self.socket)
        bulb_position = self._position_xyz(self.bulb)
        return math.sqrt(
            sum(
                (socket_coordinate - bulb_coordinate) ** 2
                for socket_coordinate, bulb_coordinate in zip(
                    socket_position, bulb_position
                )
            )
        )

    def _set_bulb_kinematic(self, enabled: bool) -> None:
        from pxr import UsdPhysics

        stage = self.joint.GetPrim().GetStage()
        bulb_prim = stage.GetPrimAtPath(CEILING_BULB_PATH)
        if not bulb_prim.IsValid():
            raise RuntimeError(f"ceiling bulb rigid body not found: {CEILING_BULB_PATH}")
        rigid_body = UsdPhysics.RigidBodyAPI(bulb_prim)
        rigid_body.CreateKinematicEnabledAttr().Set(bool(enabled))

    def _root_pose_tensor(self):
        value = self.bulb.data.root_pose_w
        return getattr(value, "torch", value)

    @staticmethod
    def _pose_components(pose_tensor) -> tuple[float, ...]:
        values = pose_tensor[0]
        if hasattr(values, "detach"):
            values = values.detach().cpu().tolist()
        return tuple(float(value) for value in values)

    @property
    def initial_root_pose_xyzw(self) -> tuple[float, ...] | None:
        if self._initial_root_pose_w is None:
            return None
        return self._pose_components(self._initial_root_pose_w)

    @property
    def current_root_pose_xyzw(self) -> tuple[float, ...]:
        return self._pose_components(self._root_pose_tensor())

    @property
    def angle_marker_visible(self) -> bool:
        """Show the true-angle marker only after the passive joint is active."""

        joint_enabled = bool(self.joint.GetJointEnabledAttr().Get())
        return joint_enabled and self.progress.state is CeilingBulbState.UNSCREWING

    def reset(self) -> None:
        self._set_bulb_kinematic(False)
        self.joint.CreateJointEnabledAttr(True).Set(True)
        self.progress.reset(self._wrapped_angle())
        self._initial_root_pose_w = self._root_pose_tensor().clone()
        self._reported_state = None
        self._report_state()

    def _report_state(self) -> None:
        if self.progress.state is self._reported_state:
            return
        self._reported_state = self.progress.state
        print(
            "[Rflyarm][CEILING_BULB] state=%s angle=%.1fdeg loosened=%.1fdeg remaining=%.1fdeg"
            % (
                self.progress.state.value,
                self.progress.logical_angle_deg,
                self.progress.loosened_angle_deg,
                self.progress.remaining_angle_deg,
            )
        )

    def observe(self, wrapped_angle_rad: float | None = None) -> None:
        """Update the screw state from one sampled angle.

        The runtime supplies a render-cadence sample shared with the bulb
        visualizations.  Calling without a sample keeps this class usable on
        its own and performs the legacy direct pose readback.
        """

        if wrapped_angle_rad is None:
            wrapped_angle_rad = self._wrapped_angle()
        else:
            wrapped_angle_rad = float(wrapped_angle_rad)
            if not math.isfinite(wrapped_angle_rad):
                raise ValueError("Ceiling bulb angle must be finite")
            self._last_wrapped_angle_rad = wrap_to_pi(wrapped_angle_rad)
        previous_state = self.progress.state
        state = self.progress.update(self._last_wrapped_angle_rad)
        if state is CeilingBulbState.UNLOCKED and previous_state is not state:
            self.joint.GetJointEnabledAttr().Set(False)
        self._report_state()
