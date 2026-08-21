"""Playback-only rotor animation for the RFlyArm hover task."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from pxr import Usd

from bulb_removal_hover_rl.tasks.manager_based.bulb_removal_hover_rl.mdp.spec import (
    ROTOR_DIRECTIONS,
)


# Physical rotor rates are above the viewport sampling rate.  Keep the display
# rate bounded so the propellers remain visibly animated instead of aliasing.
VISUAL_IDLE_RAD_S = 10.0
VISUAL_MAX_RAD_S = 80.0
ACTIVE_THRUST_N = 1.0


@dataclass
class _RotationTarget:
    attribute: object
    path: str
    offset_degrees: float = 0.0


class RotorVisualizer:
    """Animate the six RFlyArm propeller visuals without changing PhysX state."""

    def __init__(self, stage, action_term, robot, env_id: int = 0):
        self._stage = stage
        self._action_term = action_term
        self._robot = robot
        self._env_id = int(env_id)
        body_ids, body_names = robot.find_bodies(["flight_base"], preserve_order=True)
        if body_names != ["flight_base"]:
            raise RuntimeError(
                f"Expected one flight body named 'flight_base', got {body_names}"
            )
        self._body_id = int(body_ids[0])
        self._max_thrust_n = float(action_term.multirotor_dynamics.max_rotor_thrust_n)
        self._directions = torch.as_tensor(
            ROTOR_DIRECTIONS, device=robot.device, dtype=torch.float32
        )
        self._angles = torch.zeros(6, device=robot.device, dtype=torch.float32)
        self._visuals_prim = None
        self._visuals_xformable = None
        self._visuals_local_transform = None
        self._visuals_original_ops = None
        self._visuals_original_reset = False
        self._runtime_world_op_created = False
        self._runtime_world_op = None
        self._targets = self._resolve_targets()
        if len(self._targets) != 6:
            missing = [str(index) for index in range(1, 7) if index not in self._targets]
            raise RuntimeError("could not resolve visual rotors: " + ", ".join(missing))

        target_text = ", ".join(
            f"rotor_{index}->{self._targets[index].path}" for index in range(1, 7)
        )
        print(f"[INFO] Rotor visualization enabled (env_{self._env_id}): {target_text}")

    def _robot_root(self) -> "Usd.Prim":
        cfg_path = str(getattr(self._robot.cfg, "prim_path", ""))
        if "{ENV_REGEX_NS}" in cfg_path:
            cfg_path = cfg_path.replace(
                "{ENV_REGEX_NS}", f"/World/envs/env_{self._env_id}"
            )
        elif ".*" in cfg_path:
            cfg_path = cfg_path.replace(".*", str(self._env_id))
        prim = self._stage.GetPrimAtPath(cfg_path)
        if prim.IsValid():
            return prim
        raise RuntimeError(f"robot prim not found for environment {self._env_id}: {cfg_path}")

    def _resolve_targets(self) -> dict[int, _RotationTarget]:
        from pxr import Sdf, UsdGeom, UsdPhysics

        root = self._robot_root()
        visuals = self._stage.GetPrimAtPath(
            f"{root.GetPath()}/Geometry/world/flight_base/RotorVisuals"
        )
        if not visuals.IsValid():
            raise RuntimeError(f"RotorVisuals prim not found below {root.GetPath()}")

        self._visuals_prim = visuals
        self._visuals_xformable = UsdGeom.Xformable(visuals)
        self._visuals_local_transform = self._visuals_xformable.GetLocalTransformation()
        self._visuals_original_ops = self._visuals_xformable.GetOrderedXformOps()
        self._visuals_original_reset = self._visuals_xformable.GetResetXformStack()
        runtime_attr_name = "xformOp:transform:runtime_world"
        runtime_attr = visuals.GetAttribute(runtime_attr_name)
        self._runtime_world_op_created = not runtime_attr.IsValid()
        if self._runtime_world_op_created:
            edit_layer = self._stage.GetEditTarget().GetLayer()
            if not edit_layer.GetPrimAtPath(visuals.GetPath()):
                for prefix in visuals.GetPath().GetPrefixes():
                    if not edit_layer.GetPrimAtPath(prefix):
                        parent_spec = (
                            edit_layer.GetPrimAtPath(prefix.GetParentPath())
                            or edit_layer.pseudoRoot
                        )
                        Sdf.PrimSpec(parent_spec, prefix.name, Sdf.SpecifierOver)
            self._runtime_world_op = self._visuals_xformable.AddTransformOp(
                UsdGeom.XformOp.PrecisionDouble, "runtime_world"
            )
        else:
            self._runtime_world_op = UsdGeom.XformOp(runtime_attr)
        self._visuals_xformable.SetXformOpOrder(
            [self._runtime_world_op], resetXformStack=True
        )

        targets: dict[int, _RotationTarget] = {}
        for index in range(1, 7):
            prim = self._stage.GetPrimAtPath(f"{visuals.GetPath()}/rotor_{index}")
            if not prim.IsValid() or prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            attribute = prim.GetAttribute("xformOp:rotateZ")
            if not attribute.IsValid():
                continue
            value = attribute.Get()
            targets[index] = _RotationTarget(
                attribute=attribute,
                path=str(prim.GetPath()),
                offset_degrees=0.0 if value is None else float(value),
            )
        return targets

    def _sync_visual_root_to_body(self) -> None:
        """Place the playback-only visual root at flight_base's world pose."""

        body_pos = getattr(self._robot.data.body_pos_w, "torch", self._robot.data.body_pos_w)
        body_quat = getattr(self._robot.data.body_quat_w, "torch", self._robot.data.body_quat_w)
        body_pos = body_pos[self._env_id, self._body_id]
        body_quat = body_quat[self._env_id, self._body_id]
        if not bool(torch.isfinite(body_pos).all().item()) or not bool(torch.isfinite(body_quat).all().item()):
            return

        from pxr import Gf

        position = body_pos.detach().cpu().tolist()
        quaternion = body_quat.detach().cpu().tolist()
        norm = math.sqrt(sum(float(value) ** 2 for value in quaternion))
        if not math.isfinite(norm) or norm < 1.0e-8:
            return
        body_rotation = Gf.Quatd(
            float(quaternion[3]) / norm,
            float(quaternion[0]) / norm,
            float(quaternion[1]) / norm,
            float(quaternion[2]) / norm,
        )
        body_transform = Gf.Matrix4d(1.0)
        body_transform.SetRotateOnly(body_rotation)
        body_transform.SetTranslateOnly(Gf.Vec3d(*[float(value) for value in position]))
        # USD uses row-vector transforms: the authored local visual transform
        # is applied before the flight-base world transform.
        world_transform = self._visuals_local_transform * body_transform
        world_transform.Orthonormalize()
        self._runtime_world_op.Set(world_transform)

    def update(self, dt: float) -> None:
        self._sync_visual_root_to_body()
        thrust = self._action_term.actual_rotor_thrusts[self._env_id].detach().clamp(
            0.0, self._max_thrust_n
        )
        speed_ratio = torch.sqrt(thrust / self._max_thrust_n)
        speed = VISUAL_IDLE_RAD_S + (VISUAL_MAX_RAD_S - VISUAL_IDLE_RAD_S) * speed_ratio
        speed = torch.where(thrust > ACTIVE_THRUST_N, speed, torch.zeros_like(speed))
        self._angles = torch.remainder(
            self._angles + speed * self._directions * float(dt) + math.pi,
            2.0 * math.pi,
        ) - math.pi

        for index, angle in enumerate(self._angles.detach().cpu().tolist(), start=1):
            target = self._targets[index]
            target.attribute.Set(target.offset_degrees + math.degrees(float(angle)))

    def restore_usd_transform(self) -> None:
        """Restore the authored visual hierarchy when playback closes."""

        if self._visuals_xformable is None or self._visuals_original_ops is None:
            return
        self._visuals_xformable.SetXformOpOrder(
            self._visuals_original_ops,
            resetXformStack=self._visuals_original_reset,
        )
        if self._runtime_world_op_created and self._visuals_prim is not None:
            self._visuals_prim.RemoveProperty("xformOp:transform:runtime_world")


class RotorRenderHook:
    """Advance the display phase immediately before simulation rendering."""

    def __init__(self, sim, visualizer: RotorVisualizer):
        self._sim = sim
        self._visualizer = visualizer
        self._original_render = sim.render
        self._closed = False
        self._last_physics_step = int(sim.get_physics_step_count())

        def render_with_rotors(*args, **kwargs):
            if not self._closed:
                physics_step = int(self._sim.get_physics_step_count())
                step_delta = physics_step - self._last_physics_step
                if step_delta > 0:
                    self._visualizer.update(step_delta * float(self._sim.get_physics_dt()))
                    self._last_physics_step = physics_step
            return self._original_render(*args, **kwargs)

        sim.render = render_with_rotors

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._visualizer.restore_usd_transform()
            self._sim.render = self._original_render


def install_rotor_visualization(env) -> RotorRenderHook | None:
    """Install the fixed playback animation; failures never stop playback."""

    try:
        import omni.usd

        action_term = None
        for name in env.action_manager.active_terms:
            candidate = env.action_manager.get_term(name)
            if hasattr(candidate, "actual_rotor_thrusts"):
                action_term = candidate
                break
        if action_term is None:
            raise RuntimeError("no action term exposes actual_rotor_thrusts")

        visualizer = RotorVisualizer(
            stage=omni.usd.get_context().get_stage(),
            action_term=action_term,
            robot=env.scene["robot"],
            env_id=0,
        )
        return RotorRenderHook(env.sim, visualizer)
    except Exception as exc:
        warnings.warn(
            f"Rotor visualization was not installed: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


__all__ = ["RotorRenderHook", "RotorVisualizer", "install_rotor_visualization"]
