"""Cheap writer lifecycle checks that do not require the LeRobot environment."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bulb_removal_il.dataset.writer import DatasetWriterService
from bulb_removal_il.schema import HEAD_IMAGE_KEY, IMAGE_KEYS


def test_writer_commits_episode_using_dataset_metadata(tmp_path) -> None:
    service = DatasetWriterService(root=tmp_path / "dataset", repo_id="local/test")

    service._dataset = SimpleNamespace(
        meta=SimpleNamespace(total_episodes=0),
        save_episode=lambda: None,
    )
    service.begin_episode()
    service._frames_in_episode = 1

    assert service.commit_episode() == 0


def test_writer_service_slots_hold_private_lifecycle_state(tmp_path) -> None:
    service = DatasetWriterService(
        root=tmp_path / "dataset",
        repo_id="local/test",
    )
    assert service._dataset is None
    assert service._episode_open is False
    service.begin_episode()
    assert service._episode_open is True
    service.abort_episode()
    assert service._episode_open is False


def test_writer_service_requires_both_rgb_streams(tmp_path) -> None:
    service = DatasetWriterService(
        root=tmp_path / "dataset",
        repo_id="local/test",
    )
    images = {image_key: np.zeros((480, 640, 3), dtype=np.uint8) for image_key in IMAGE_KEYS}
    assert set(service._validated_images(images)) == set(IMAGE_KEYS)
    with pytest.raises(ValueError, match="missing image"):
        service._validated_images({HEAD_IMAGE_KEY: images[HEAD_IMAGE_KEY]})
