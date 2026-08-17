"""Task environment with render-only bulb-removal visualization."""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnv

from .visualization import BulbRemovalVisualizer


class BulbRemovalRlEnv(ManagerBasedRLEnv):
    """Manager-based environment that visualizes every parallel task instance."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        self._task_visualizer = None
        self._task_visualizer_uses_registry = False
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)

        has_marker_backend = any(
            visualizer.supports_markers() for visualizer in self.sim.visualizers
        )
        if has_marker_backend or render_mode == "rgb_array":
            try:
                self._task_visualizer = BulbRemovalVisualizer(
                    self,
                    use_marker_registry=has_marker_backend,
                )
                self._task_visualizer_uses_registry = has_marker_backend
                if has_marker_backend:
                    self._make_frame_markers_visible_through_glass()
            except Exception:
                if self._task_visualizer is not None:
                    self._task_visualizer.close()
                    self._task_visualizer = None
                self._task_visualizer_uses_registry = False
                super().close()
                raise

    def _make_frame_markers_visible_through_glass(self) -> None:
        """Allow the four selected task-frame axes to be seen through glass."""

        from pxr import Usd, UsdGeom

        # Isaac Lab hides visualization-marker prototypes from secondary rays
        # by default.  Rays transmitted through OmniGlass are secondary rays,
        # which otherwise makes the task axes disappear when viewed from above.
        # Use the backend's actual path because Kit adds a suffix if the
        # configured point-instancer path is already occupied.
        if self._task_visualizer is None:
            return
        for marker_root_path in self._task_visualizer.frame_marker_prim_paths.values():
            marker_root = self.sim.stage.GetPrimAtPath(marker_root_path)
            if not marker_root.IsValid():
                continue
            for prim in Usd.PrimRange(marker_root):
                if not prim.IsA(UsdGeom.Gprim):
                    continue
                attribute = prim.GetAttribute("primvars:invisibleToSecondaryRays")
                if attribute.IsValid():
                    attribute.Set(False)

    def render(self, recompute: bool = False):
        """Refresh USD markers before an offscreen video frame is captured."""

        if (
            self._task_visualizer is not None
            and not self._task_visualizer_uses_registry
        ):
            self._task_visualizer.update()
        return super().render(recompute=recompute)

    def close(self):
        if self._task_visualizer is not None:
            self._task_visualizer.close()
            self._task_visualizer = None
        self._task_visualizer_uses_registry = False
        super().close()
