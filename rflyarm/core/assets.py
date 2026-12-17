"""Asset paths resolved from the checkout, independent of the working directory."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORLD_DIR = REPO_ROOT / "Collected_World"
MODEL_DIR = REPO_ROOT / "model"
URDF_PATH = MODEL_DIR / "urdf" / "flight.urdf"
