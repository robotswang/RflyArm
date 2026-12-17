"""Wire-contract tests for the ROS-side ACT inference client."""

from __future__ import annotations

import numpy as np
import pytest

from bulb_removal_il.inference import client as client_module
from bulb_removal_il.schema import HAND_IMAGE_KEY, HEAD_IMAGE_KEY


def test_client_sends_observation_and_receives_action_chunk(monkeypatch) -> None:
    connection = object()
    sent = []
    monkeypatch.setattr(client_module, "connect_unix", lambda *_args, **_kwargs: connection)
    monkeypatch.setattr(client_module, "send_message", lambda conn, payload: sent.append((conn, payload)))
    monkeypatch.setattr(
        client_module,
        "recv_message",
        lambda _conn: {
            "ok": True,
            "timestamp_ns": 99,
            "actions": np.ones((2, 6), dtype=np.float32),
            "inference_ms": 4.5,
        },
    )

    image = np.zeros((480, 640, 3), dtype=np.uint8)
    client = client_module.ActInferenceClient("/tmp/act.sock")
    actions, inference_ms = client.predict_chunk(
        state=np.zeros(6, dtype=np.float32),
        images={HEAD_IMAGE_KEY: image, HAND_IMAGE_KEY: image},
        timestamp_ns=99,
    )

    assert sent[0][0] is connection
    assert sent[0][1]["type"] == "predict_chunk"
    assert sent[0][1]["timestamp_ns"] == 99
    assert actions.shape == (2, 6)
    assert inference_ms == 4.5


def test_client_rejects_mismatched_response_timestamp(monkeypatch) -> None:
    connection = object()
    monkeypatch.setattr(client_module, "connect_unix", lambda *_args, **_kwargs: connection)
    monkeypatch.setattr(client_module, "send_message", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        client_module,
        "recv_message",
        lambda _conn: {
            "ok": True,
            "timestamp_ns": 100,
            "actions": np.ones((2, 6), dtype=np.float32),
        },
    )
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    client = client_module.ActInferenceClient("/tmp/act.sock")

    with pytest.raises(RuntimeError, match="timestamp mismatch"):
        client.predict_chunk(
            state=np.zeros(6, dtype=np.float32),
            images={HEAD_IMAGE_KEY: image, HAND_IMAGE_KEY: image},
            timestamp_ns=99,
        )
