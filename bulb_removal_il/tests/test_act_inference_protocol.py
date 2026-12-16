"""Lightweight tests for ACT service validation without loading model weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bulb_removal_il.inference.server import (
    ActInferenceService,
    resolve_checkpoint,
    validate_observation_payload,
    validate_policy_contract,
)
from bulb_removal_il.schema import HAND_IMAGE_KEY, HEAD_IMAGE_KEY


def test_resolve_checkpoint_accepts_training_output_root(tmp_path: Path) -> None:
    model = tmp_path / "checkpoints" / "020000" / "pretrained_model"
    model.mkdir(parents=True)
    for name in (
        "config.json",
        "model.safetensors",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    ):
        (model / name).write_text(json.dumps({}), encoding="utf-8")
    (tmp_path / "checkpoints" / "last").symlink_to("020000")

    assert resolve_checkpoint(tmp_path) == model.resolve()


def test_validate_observation_payload_enforces_training_shapes() -> None:
    message = {
        "state": np.zeros(6, dtype=np.float32),
        HEAD_IMAGE_KEY: np.zeros((480, 640, 3), dtype=np.uint8),
        HAND_IMAGE_KEY: np.zeros((480, 640, 3), dtype=np.uint8),
    }

    state, head, hand = validate_observation_payload(message)

    assert state.shape == (6,)
    assert head.flags.c_contiguous and hand.flags.c_contiguous
    bad = dict(message)
    bad[HAND_IMAGE_KEY] = np.zeros((3, 480, 640), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        validate_observation_payload(bad)


def test_validate_policy_contract_requires_project_shapes() -> None:
    feature = lambda shape: type("Feature", (), {"shape": shape})()
    config = type(
        "Config",
        (),
        {
            "type": "act",
            "chunk_size": 100,
            "input_features": {
                "observation.images.head": feature((3, 480, 640)),
                "observation.images.hand": feature((3, 480, 640)),
                "observation.state": feature((6,)),
            },
            "output_features": {"action": feature((6,))},
        },
    )()

    validate_policy_contract(config)
    config.output_features = {"action": feature((7,))}
    with pytest.raises(ValueError, match="output contract"):
        validate_policy_contract(config)


def test_inference_service_protocol_handles_ping_reset_predict_and_shutdown() -> None:
    service = object.__new__(ActInferenceService)
    service.checkpoint = Path("/tmp/model")
    service.device = "cpu"
    service.execute_steps = 2
    service.config = type("Config", (), {"type": "act", "chunk_size": 100})()
    resets = []
    service.reset = lambda: resets.append(True)
    service.predict_chunk = lambda *_args: (np.ones((2, 6), dtype=np.float32), 12.5)

    ping, shutdown = service.handle({"type": "ping"})
    reset, _ = service.handle({"type": "reset"})
    predicted, _ = service.handle(
        {
            "type": "predict_chunk",
            "timestamp_ns": 123,
            "state": np.zeros(6, dtype=np.float32),
            HEAD_IMAGE_KEY: np.zeros((480, 640, 3), dtype=np.uint8),
            HAND_IMAGE_KEY: np.zeros((480, 640, 3), dtype=np.uint8),
        }
    )
    stopped, should_stop = service.handle({"type": "shutdown"})

    assert ping["ok"] and not shutdown
    assert reset["ok"] and resets == [True]
    assert predicted["timestamp_ns"] == 123
    assert predicted["actions"].shape == (2, 6)
    assert stopped["ok"] and should_stop
