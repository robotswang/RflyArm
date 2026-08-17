"""Render-only visualization for every parallel bulb-removal environment."""

from __future__ import annotations

import math

import torch

from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul


ANGLE_MARKER_RADIUS_M = 0.008
ANGLE_MARKER_ORBIT_RADIUS_M = 0.035

# FrameTransformer's built-in debug callback always draws its source, every
# target, and source-to-target connecting lines.  Use the same Isaac Lab RGB
# frame asset in four separate marker groups so the task frames can be selected
# independently without changing the data used by observations and rewards.
TASK_FRAME_MARKER_CFG = FRAME_MARKER_CFG.copy()
TASK_FRAME_MARKER_CFG.markers.pop("connecting_line")
TASK_FRAME_MARKER_CFG.markers["frame"].scale = (0.10, 0.10, 0.10)
TASK_FRAME_MARKER_PATHS = {
    "tcp": "/Visuals/RFlyArmBulbRemovalTaskFrames/tcp",
    "left_fingertip": "/Visuals/RFlyArmBulbRemovalTaskFrames/left_fingertip",
    "right_fingertip": "/Visuals/RFlyArmBulbRemovalTaskFrames/right_fingertip",
    "bulb_grasp_point": "/Visuals/RFlyArmBulbRemovalTaskFrames/bulb_grasp_point",
}


def _task_frame_marker_cfg(prim_path: str):
    """Build one independently visible RGB-frame marker entity."""

    cfg = TASK_FRAME_MARKER_CFG.copy()
    cfg.prim_path = prim_path
    return cfg


class _UsdMarker:
    """One non-physical USD sphere with a mutable world position."""

    def __init__(self, stage, path: str, color: tuple[float, float, float]):
        from pxr import Gf, UsdGeom

        prim = UsdGeom.Sphere.Define(stage, path)
        prim.GetRadiusAttr().Set(ANGLE_MARKER_RADIUS_M)
        prim.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])
        self._prim = prim.GetPrim()

        self._translate = UsdGeom.Xformable(self._prim).AddTranslateOp()
        self._imageable = UsdGeom.Imageable(self._prim)
        self._imageable.MakeVisible()

    def update(self, position: tuple[float, float, float]) -> None:
        from pxr import Gf

        self._translate.Set(Gf.Vec3d(*position))

    def set_visibility(self, visible: bool) -> None:
        if visible:
            self._imageable.MakeVisible()
        else:
            self._imageable.MakeInvisible()


class BulbRemovalVisualizer:
    """Show angle state and preload manually enabled task frames in renderers."""

    _COLORS = {
        "locked": (0.1, 1.0, 0.1),
        "release": (1.0, 0.1, 0.1),
        "current": (1.0, 0.8, 0.05),
    }

    def __init__(
        self,
        env,
        *,
        use_marker_registry: bool = True,
    ):
        self.env = env
        self._debug_vis_handle = None

        # The FrameTransformer sensors remain the single source of truth for
        # all task poses.  Their built-in debug drawing is disabled.  Every
        # rendering mode preloads four independent frame entities without
        # connectors, but keeps them hidden until the user enables visibility
        # manually in the Stage tree.
        self.ee_frame = env.scene["ee_frame"]
        self.bulb_frame = env.scene["bulb_frame"]
        self._frame_markers: dict[str, VisualizationMarkers] = {}
        for name, prim_path in TASK_FRAME_MARKER_PATHS.items():
            self._frame_markers[name] = VisualizationMarkers(
                _task_frame_marker_cfg(prim_path)
            )

        self._markers: list[dict[str, _UsdMarker]] = []
        root = "/World/RflyArmBulbRemovalDebug"
        for env_id in range(env.num_envs):
            env_root = f"{root}/env_{env_id:04d}"
            self._markers.append(
                {
                    "locked": _UsdMarker(
                        env.sim.stage, f"{env_root}/locked", self._COLORS["locked"]
                    ),
                    "release": _UsdMarker(
                        env.sim.stage, f"{env_root}/release", self._COLORS["release"]
                    ),
                    "current": _UsdMarker(
                        env.sim.stage, f"{env_root}/current", self._COLORS["current"]
                    ),
                }
            )

        if use_marker_registry:
            self._debug_vis_handle = env.sim.vis_marker_registry.add_debug_vis_callback(self)
        # Populate every frame once, then default-hide its PointInstancer.  A
        # user can reveal any group from the Kit Stage tree; the next callback
        # resumes updating that now-visible marker automatically.
        self.update()
        for marker in self._frame_markers.values():
            marker.set_visibility(False)

    def update(self) -> None:
        """Refresh marker transforms before a live or offscreen render."""

        self._debug_vis_callback(None)

    @property
    def frame_marker_prim_paths(self) -> dict[str, str]:
        """Map each semantic frame to its independently visible USD root."""

        resolved_paths: dict[str, str] = {}
        for name, marker in self._frame_markers.items():
            backend_path = next(
                (
                    str(backend.prim_path)
                    for backend in getattr(marker, "_backends", ())
                    if hasattr(backend, "stage") and hasattr(backend, "prim_path")
                ),
                None,
            )
            if backend_path is not None:
                resolved_paths[name] = backend_path
                continue

            # The facade's configured path is public and covers the usual
            # no-collision case if a future Isaac Lab release changes its
            # private backend storage.
            configured_path = str(marker.prim_path)
            if self.env.sim.stage.GetPrimAtPath(configured_path).IsValid():
                resolved_paths[name] = configured_path
        return resolved_paths

    def set_frame_visibility(self, frame_name: str, visible: bool) -> None:
        """Set one task-frame entity's visibility without affecting the others."""

        try:
            marker = self._frame_markers[frame_name]
        except KeyError as error:
            raise KeyError(
                f"Unknown task frame {frame_name!r}; expected one of {tuple(self._frame_markers)}"
            ) from error
        marker.set_visibility(visible)

    def _debug_vis_callback(self, _event) -> None:
        """Update all environment markers from the current GPU state."""

        if not self.bulb_frame.is_initialized:
            return
        if self._frame_markers and not self.ee_frame.is_initialized:
            return

        bulb_data = self.bulb_frame.data

        def target_pose(data, name: str):
            names = list(data.target_frame_names)
            try:
                index = names.index(name)
            except ValueError:
                candidates = [i for i, value in enumerate(names) if value.startswith(f"{name}_")]
                if len(candidates) != 1:
                    raise KeyError(f"Frame {name!r} not found in {names}")
                index = candidates[0]
            return data.target_pos_w.torch[:, index], data.target_quat_w.torch[:, index]

        bulb_position, bulb_quaternion = target_pose(bulb_data, "bulb")
        socket_position = bulb_data.source_pos_w.torch
        socket_quaternion = bulb_data.source_quat_w.torch

        if self._frame_markers:
            ee_data = self.ee_frame.data
            tcp_position, tcp_quaternion = target_pose(ee_data, "ee_tcp")
            left_position, left_quaternion = target_pose(ee_data, "left_fingertip")
            right_position, right_quaternion = target_pose(ee_data, "right_fingertip")
            grasp_position, grasp_quaternion = target_pose(bulb_data, "grasp_ring")
            frame_poses = {
                "tcp": (tcp_position, tcp_quaternion),
                "left_fingertip": (left_position, left_quaternion),
                "right_fingertip": (right_position, right_quaternion),
                "bulb_grasp_point": (grasp_position, grasp_quaternion),
            }
            for name, marker in self._frame_markers.items():
                position, quaternion = frame_poses[name]
                marker.visualize(
                    translations=position,
                    orientations=quaternion,
                )

        socket_pose = torch.cat((socket_position, socket_quaternion), dim=-1)
        bulb_pose = torch.cat((bulb_position, bulb_quaternion), dim=-1)

        # Match simulation/visualization/markers.py: relative bulb twist about
        # the socket's local Z axis, wrapped to [-pi, pi).
        relative_quaternion = quat_mul(
            quat_conjugate(socket_pose[:, 3:7]), bulb_pose[:, 3:7]
        )
        angle = 2.0 * torch.atan2(relative_quaternion[:, 2], relative_quaternion[:, 3])
        angle = torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi

        radius = ANGLE_MARKER_ORBIT_RADIUS_M
        locked_local = socket_pose.new_tensor((radius, 0.0, 0.0)).expand(self.env.num_envs, -1)
        release_local = socket_pose.new_tensor((-radius, 0.0, 0.0)).expand(self.env.num_envs, -1)
        current_local = torch.stack(
            (radius * torch.cos(angle), radius * torch.sin(angle), torch.zeros_like(angle)), dim=-1
        )
        locked_position = socket_pose[:, :3] + quat_apply(socket_pose[:, 3:7], locked_local)
        release_position = socket_pose[:, :3] + quat_apply(socket_pose[:, 3:7], release_local)
        current_position = socket_pose[:, :3] + quat_apply(socket_pose[:, 3:7], current_local)

        positions = {
            "locked": locked_position.detach().cpu().tolist(),
            "release": release_position.detach().cpu().tolist(),
            "current": current_position.detach().cpu().tolist(),
        }

        for env_id, markers in enumerate(self._markers):
            markers["locked"].update(positions["locked"][env_id])
            markers["release"].update(positions["release"][env_id])
            markers["current"].update(positions["current"][env_id])

    def close(self) -> None:
        """Unregister the render callback before the environment is destroyed."""

        if self._debug_vis_handle is not None:
            self.env.sim.vis_marker_registry.clear_debug_vis_callback(self)
            self._debug_vis_handle = None
        for marker in self._frame_markers.values():
            marker.set_visibility(False)
        for markers in self._markers:
            for marker in markers.values():
                marker.set_visibility(False)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
