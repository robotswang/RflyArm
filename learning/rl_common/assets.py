"""USD assets shared by the fixed and hovering tasks."""

from rflyarm.core.assets import WORLD_DIR

RFLYARM_USD = WORLD_DIR / "SubUSDs" / "rflyarm_flu.usda"
TARGET_BULB_USD = WORLD_DIR / "SubUSDs" / "target_bulb.usd"
for _asset in (RFLYARM_USD, TARGET_BULB_USD):
    if not _asset.is_file():
        raise FileNotFoundError(f"Missing RFlyArm training asset: {_asset}")
