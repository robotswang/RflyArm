"""Validate ACT tensor semantics without importing ROS, torch or LeRobot.

Run python -m learning.il_common.checkpoints <checkpoint> on the training
machine to attach portable metadata before copying a pretrained_model folder.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .contract import ACTION_KEY, ACTION_NAMES, DATASET_FPS, STATE_KEY

MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
)
TRAIN_CONFIG = "train_config.json"
SIDECAR = "rflyarm_contract.json"
VERSION = "rflyarm_act_contract_v1"


def find_checkpoint(path: str | Path, required: tuple[str, ...]) -> Path:
    root = Path(path).expanduser()
    candidates = (root, root / "pretrained_model", root / "checkpoints/last/pretrained_model")
    missing = {}
    for candidate in candidates:
        absent = [name for name in required if not (candidate / name).is_file()]
        if not absent:
            return candidate.resolve(strict=True)
        missing[str(candidate)] = absent
    raise FileNotFoundError(f"no complete LeRobot pretrained model found for {root}: {missing}")


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read ACT metadata: {path}") from error
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


@contextmanager
def policy_config_directory(checkpoint: Path) -> Iterator[Path]:
    """Supply LeRobot with a typed ACT configuration without editing the checkpoint."""
    config = _read(checkpoint / "config.json")
    if "type" in config:
        yield checkpoint
        return

    # Some LeRobot 0.6.1 saves omit the top-level discriminator but retain
    # the full typed policy in train_config.json. Require every field to agree.
    policy = _read(checkpoint / TRAIN_CONFIG).get("policy")
    if not config or policy != {**config, "type": "act"}:
        raise ValueError(
            f"Missing policy type in {checkpoint / 'config.json'} without a matching "
            "ACT policy in train_config.json"
        )

    with TemporaryDirectory(prefix="rflyarm-act-") as directory:
        path = Path(directory)
        (path / "config.json").write_text(json.dumps(policy), encoding="utf-8")
        yield path


def _training_metadata(checkpoint: Path) -> dict:
    config = _read(checkpoint / TRAIN_CONFIG)
    dataset = config.get("dataset")
    root = dataset.get("root") if isinstance(dataset, dict) else None
    if not isinstance(root, str) or not root:
        raise ValueError(f"missing training dataset root in {checkpoint / TRAIN_CONFIG}")
    return _read(Path(root).expanduser() / "meta/info.json")


def _config_digest(checkpoint: Path) -> str:
    return hashlib.sha256((checkpoint / TRAIN_CONFIG).read_bytes()).hexdigest()


def export_contract(checkpoint: str | Path) -> Path:
    """Write a small portable description only when explicitly requested."""
    model = find_checkpoint(checkpoint, (*MODEL_FILES, TRAIN_CONFIG))
    info = _training_metadata(model)
    features = info.get("features")
    if not isinstance(features, dict) or not all(key in features for key in (STATE_KEY, ACTION_KEY)):
        raise ValueError("training metadata lacks state/action features")
    description = {
        "schema": VERSION,
        "train_config_sha256": _config_digest(model),
        "robot_type": info.get("robot_type"),
        "fps": info.get("fps"),
        "features": {key: features[key] for key in (STATE_KEY, ACTION_KEY)},
    }
    output = model / SIDECAR
    with output.open("x", encoding="utf-8") as stream:
        json.dump(description, stream, indent=2)
        stream.write("\n")
    return output


def validate_dataset_contract(
    checkpoint: Path, *, robot_type: str, state_names: tuple[str, ...], required: bool
) -> None:
    """Keep legacy fixed models loadable even when their dataset is unavailable."""
    sidecar = checkpoint / SIDECAR
    if sidecar.exists():
        info = _read(sidecar)
        if info.get("schema") != VERSION or info.get("train_config_sha256") != _config_digest(
            checkpoint
        ):
            raise ValueError(f"ACT metadata does not match training configuration: {sidecar}")
    elif required:
        info = _training_metadata(checkpoint)
    else:
        # Fixed-platform checkpoints historically carried only the policy files.
        return
    if info.get("robot_type") != robot_type:
        raise ValueError(f"checkpoint dataset robot_type must be {robot_type!r}")
    if info.get("fps", DATASET_FPS) != DATASET_FPS:
        raise ValueError(f"checkpoint dataset fps must be {DATASET_FPS}")
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError("checkpoint dataset has no feature metadata")
    for key, names in ((STATE_KEY, state_names), (ACTION_KEY, ACTION_NAMES)):
        feature = features.get(key)
        if not isinstance(feature, dict) or (
            feature.get("shape") != [len(names)] or feature.get("names") != list(names)
        ):
            raise ValueError(f"checkpoint feature {key!r} has incompatible shape or field order")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    print(export_contract(parser.parse_args().checkpoint))
