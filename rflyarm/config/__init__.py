"""Validated simulator settings shared across startup and runtime."""

from dataclasses import dataclass, fields, replace
import os
from pathlib import Path

from rflyarm.core.assets import REPO_ROOT
from rflyarm.core.timing import PHYSICS_HZ, RENDER_HZ

DEFAULT_CONFIG = REPO_ROOT / "config/simulation/default.yaml"


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    device: str = "cuda:0"
    cameras: bool = True
    lidar: bool = True
    lidar_motion_bvh: bool = False
    physics_hz: int = PHYSICS_HZ
    render_hz: int = RENDER_HZ

    def __post_init__(self):
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a nonempty string")
        for name in ("cameras", "lidar", "lidar_motion_bvh"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if (self.physics_hz, self.render_hz) != (PHYSICS_HZ, RENDER_HZ) or any(
            type(hz) is not int for hz in (self.physics_hz, self.render_hz)
        ):
            raise ValueError("Simulation timing requires 250 Hz physics and 50 Hz rendering")

    def with_environment(self, env):
        # Preserve the legacy flag semantics, including non-0 truthy strings.
        return replace(
            self,
            cameras=env.get("RFLYARM_ENABLE_CAMERAS", str(int(self.cameras))) != "0",
            lidar=env.get("RFLYARM_ENABLE_LIDAR", str(int(self.lidar))) != "0",
            lidar_motion_bvh=env.get("RFLYARM_LIDAR_MOTION_BVH", str(int(self.lidar_motion_bvh))) == "1",
        )


def load_config(path=None):
    import yaml

    source = Path(path or os.environ.get("RFLYARM_CONFIG") or DEFAULT_CONFIG).expanduser()
    values = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"{source} must contain a settings mapping")
    unknown = values.keys() - {f.name for f in fields(SimulationConfig)}
    if unknown:
        raise ValueError(f"unknown settings in {source}: {unknown}")
    return SimulationConfig(**values)
