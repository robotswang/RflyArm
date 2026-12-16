"""Compatibility contracts for the two published RFlyArm PPO tasks."""

from dataclasses import dataclass
from importlib import import_module
import sys

from rflyarm.core.assets import REPO_ROOT


@dataclass(frozen=True)
class TaskProfile:
    gym_id: str
    package: str
    observation_dim: int
    init_at_random_ep_len: bool

    def register(self) -> None:
        """Load this checkout's extension, even when invoked outside its project directory."""
        source = str(REPO_ROOT / self.package / "source" / self.package)
        if source not in sys.path:
            sys.path.insert(0, source)
        import_module(f"{self.package}.tasks")


FIXED = TaskProfile("Isaac-RFlyArm-BulbRemoval-v0", "bulb_removal_rl", 23, True)
HOVER = TaskProfile("Isaac-RFlyArm-BulbRemoval-Hover-v0", "bulb_removal_hover_rl", 38, False)
TASKS = {profile.gym_id: profile for profile in (FIXED, HOVER)}
