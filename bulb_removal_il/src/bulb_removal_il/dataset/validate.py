"""Validation for the final LeRobot v3 dataset, not an intermediate format."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..schema import (
    ACTION_KEY,
    DATASET_FPS,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_KEYS,
    IMAGE_WIDTH,
    STATE_KEY,
    lerobot_features,
    validate_action,
    validate_state,
)


@dataclass(slots=True)
class ValidationReport:
    root: str
    total_episodes: int = 0
    total_frames: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"ok": self.ok}


def _as_numpy(value: Any) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach().cpu().numpy()
    return np.asarray(value)


def validate_dataset(
    *, root: str | Path, repo_id: str, decode_sample: bool = True
) -> ValidationReport:
    """Load and inspect a finalized local LeRobot v3 dataset."""

    root_path = Path(root).resolve()
    report = ValidationReport(root=str(root_path))
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        dataset = LeRobotDataset(
            repo_id=repo_id,
            root=root_path,
            video_backend="pyav",
            return_uint8=True,
        )
    except Exception as error:
        report.errors.append(f"failed to reopen LeRobot dataset: {type(error).__name__}: {error}")
        return report

    report.total_episodes = int(dataset.meta.total_episodes)
    report.total_frames = int(dataset.meta.total_frames)
    if dataset.meta.info.codebase_version != "v3.0":
        report.errors.append(
            f"dataset codebase version is {dataset.meta.info.codebase_version!r}, expected 'v3.0'"
        )
    if int(dataset.meta.info.fps) != DATASET_FPS:
        report.errors.append(f"dataset fps is {dataset.meta.info.fps}, expected {DATASET_FPS}")
    expected = lerobot_features()
    for key, feature in expected.items():
        actual = dataset.meta.features.get(key)
        if actual is None:
            report.errors.append(f"missing feature {key}")
        elif tuple(actual.get("shape", ())) != tuple(feature["shape"]):
            report.errors.append(f"feature {key} shape is {actual.get('shape')}, expected {feature['shape']}")
        elif actual.get("dtype") != feature["dtype"]:
            report.errors.append(f"feature {key} dtype is {actual.get('dtype')}, expected {feature['dtype']}")
    if report.total_episodes <= 0:
        report.errors.append("dataset contains no committed episodes")
    if report.total_frames <= 0:
        report.errors.append("dataset contains no committed frames")

    if report.total_episodes:
        episode_lengths = [int(length) for length in dataset.meta.episodes["length"]]
        if sum(episode_lengths) != report.total_frames:
            report.errors.append(
                f"episode lengths sum to {sum(episode_lengths)}, dataset reports {report.total_frames} frames"
            )

    # Validate all numeric samples without decoding every video frame.  This
    # catches a corrupt action/state row while keeping validation practical for
    # a large RGB dataset.
    if report.total_frames:
        try:
            raw = dataset.hf_dataset
            states = np.asarray(raw[STATE_KEY], dtype=np.float32)
            actions = np.asarray(raw[ACTION_KEY], dtype=np.float32)
            if states.shape != (report.total_frames, 6):
                report.errors.append(
                    f"state table has shape {states.shape}, expected ({report.total_frames}, 6)"
                )
            if actions.shape != (report.total_frames, 6):
                report.errors.append(
                    f"action table has shape {actions.shape}, expected ({report.total_frames}, 6)"
                )
            if not report.errors:
                for state in states:
                    validate_state(state)
                for action in actions:
                    validate_action(action)
        except Exception as error:
            report.errors.append(f"failed to validate numeric frame tables: {type(error).__name__}: {error}")

    if decode_sample and report.total_frames:
        try:
            sample = dataset[0]
            state = _as_numpy(sample[STATE_KEY]).astype(np.float32, copy=False)
            action = _as_numpy(sample[ACTION_KEY]).astype(np.float32, copy=False)
            validate_state(state)
            validate_action(action)
            # LeRobot's video decoder returns channel-first tensors even
            # though the on-disk feature declaration and collector input are
            # HWC.  Accept that canonical decoded representation (and HWC
            # from alternate backends) while retaining an exact size check.
            for image_key in IMAGE_KEYS:
                image = _as_numpy(sample[image_key])
                valid_image_shape = image.shape in (
                    (IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH),
                    (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS),
                )
                if not valid_image_shape or image.dtype != np.uint8:
                    report.errors.append(
                        f"decoded {image_key} has shape/dtype "
                        f"{image.shape}/{image.dtype}, expected "
                        "(3, 480, 640) or (480, 640, 3)/uint8"
                    )
        except Exception as error:
            report.errors.append(f"failed to decode first data sample: {type(error).__name__}: {error}")

    return report
