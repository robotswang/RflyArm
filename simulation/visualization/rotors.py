"""Purely visual USD-propeller synchronization driven by applied thrust."""

from __future__ import annotations

import math

import torch
from pxr import Gf, UsdGeom

from simulation.robot.spec import MAX_THRUST_N, ROTOR_DIRECTIONS


VISUAL_IDLE_RAD_S = 10.0
VISUAL_MAX_RAD_S = 80.0
ACTIVE_THRUST_N = 1.0


class RotorVisualizer:
    """Animate six visual USD propellers without altering PhysX dynamics."""

    def __init__(self, stage, rotor_visuals_root: str, device, robot):
        self.stage = stage
        self.device = device
        self.robot = robot
        body_ids, body_names = robot.find_bodies(["flight_base"], preserve_order=True)
        if body_names != ["flight_base"]:
            raise RuntimeError(f"Expected flight_base for rotor display, got {body_names}")
        self.body_id = body_ids[0]
        root = UsdGeom.Xformable(stage.GetPrimAtPath(rotor_visuals_root))
        if not root:
            raise RuntimeError(f"Visual rotor root not found: {rotor_visuals_root}")
        # PhysX/Fabric moves the body without updating its authored USD pose.
        # Animated USD children otherwise retain that stale parent transform.
        # Preserve the mount's FLU conversion, then explicitly synchronize its
        # world pose. Reset inheritance so a live USD parent cannot apply the
        # same body motion twice (e.g. when switching physics output modes).
        self.mount_local = Gf.Matrix4d(root.GetLocalTransformation())
        root.ClearXformOpOrder()
        self.body_pose_op = root.AddTransformOp(opSuffix="bodyFollow")
        root.SetResetXformStack(True)
        self.rotate_attributes = []
        for index in range(1, 7):
            path = f"{rotor_visuals_root}/rotor_{index}"
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(f"Visual rotor prim not found: {path}")
            rotate = prim.GetAttribute("xformOp:rotateZ")
            if not rotate.IsValid():
                raise RuntimeError(f"Visual rotor has no rotateZ op: {path}")
            self.rotate_attributes.append(rotate)
        self.directions = torch.tensor(ROTOR_DIRECTIONS, device=self.device, dtype=torch.float32).reshape(1, 6)
        self.angles = torch.zeros((1, 6), device=self.device, dtype=torch.float32)
        self.angular_velocity = torch.zeros_like(self.angles)
        self.cumulative_rotation = torch.zeros_like(self.angles)

    def advance(self, applied_thrust: torch.Tensor, dt: float) -> None:
        """Advance visual phase on the simulation device without touching USD."""

        thrust = torch.clamp(applied_thrust, 0.0, MAX_THRUST_N)
        speed_ratio = torch.sqrt(thrust / MAX_THRUST_N)
        speed = VISUAL_IDLE_RAD_S + (VISUAL_MAX_RAD_S - VISUAL_IDLE_RAD_S) * speed_ratio
        speed = torch.where(thrust > ACTIVE_THRUST_N, speed, torch.zeros_like(speed))
        self.angular_velocity = speed * self.directions

        delta = self.angular_velocity * float(dt)
        self.cumulative_rotation += delta
        self.angles = torch.remainder(self.angles + delta + math.pi, 2.0 * math.pi) - math.pi

    def sync_to_usd(self) -> list[float]:
        """Copy measured body pose and six display angles at render cadence."""

        pose = self.robot.data.body_link_pose_w
        body = getattr(pose, "torch", pose)[0, self.body_id]
        # One host transfer per frame serves the rotors, lidar and transform.
        values = torch.cat((body, self.angles[0])).detach().cpu().tolist()
        pose = values[:7]
        px, py, pz, qx, qy, qz, qw = pose
        if not all(math.isfinite(value) for value in pose):
            raise RuntimeError("Cannot display rotors with a non-finite body pose")
        quaternion = Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz))
        if quaternion.GetLength() < 1.0e-8:
            raise RuntimeError("Cannot display rotors with a zero body quaternion")
        body_world = Gf.Matrix4d(1)
        body_world.SetRotate(quaternion.GetNormalized())
        body_world.SetTranslateOnly(Gf.Vec3d(px, py, pz))
        # USD uses row-vector matrices: mount-local precedes body-to-world.
        self.body_pose_op.Set(self.mount_local * body_world)

        for angle, attribute in zip(values[7:], self.rotate_attributes):
            attribute.Set(math.degrees(float(angle)))
        return pose

    def update(self, applied_thrust: torch.Tensor, dt: float) -> None:
        """Advance and immediately synchronize (compatibility helper)."""

        self.advance(applied_thrust, dt)
        self.sync_to_usd()

    def position_error(self) -> torch.Tensor:
        """Return wrapped USD-angle minus commanded-angle error."""
        measured = torch.tensor(
            [math.radians(float(attribute.Get())) for attribute in self.rotate_attributes],
            device=self.device,
            dtype=self.angles.dtype,
        ).reshape(1, 6)
        return torch.remainder(measured - self.angles + math.pi, 2.0 * math.pi) - math.pi
