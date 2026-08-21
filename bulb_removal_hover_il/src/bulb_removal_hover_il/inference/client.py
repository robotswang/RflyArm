"""Synchronous client for the hover ACT inference service."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from ..ipc import connect_unix, recv_message, send_message
from ..schema import (
    DATASET_CONTRACT,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_KEYS,
    ROBOT_TYPE,
    validate_state,
)


class HoverActInferenceClient:
    """Request v2 measured-joint action chunks for 18-D observations."""

    def __init__(self, socket_path: str | Path, *, timeout_s: float = 10.0) -> None:
        self.connection = connect_unix(socket_path, timeout_s=timeout_s)

    def _request(self, payload: dict) -> dict:
        send_message(self.connection, payload)
        response = recv_message(self.connection)
        if not isinstance(response, dict) or not response.get("ok"):
            detail = response.get("error") if isinstance(response, dict) else repr(response)
            raise RuntimeError(f"hover ACT service rejected request: {detail}")
        return response

    def ping(self) -> dict:
        response = self._request({"type": "ping"})
        if response.get("dataset_contract") != DATASET_CONTRACT:
            raise RuntimeError(
                "hover ACT service contract mismatch: "
                f"expected {DATASET_CONTRACT!r}, got {response.get('dataset_contract')!r}"
            )
        if response.get("robot_type") != ROBOT_TYPE:
            raise RuntimeError(
                "hover ACT service robot_type mismatch: "
                f"expected {ROBOT_TYPE!r}, got {response.get('robot_type')!r}"
            )
        return response

    def reset(self) -> None:
        self._request({"type": "reset"})

    def predict_chunk(
        self,
        *,
        state: np.ndarray,
        images: Mapping[str, np.ndarray],
        timestamp_ns: int,
    ) -> tuple[np.ndarray, float]:
        state_array = validate_state(state)
        missing = [key for key in IMAGE_KEYS if key not in images]
        if missing:
            raise ValueError(f"missing inference images: {missing}")
        requested_timestamp_ns = int(timestamp_ns)
        response = self._request(
            {
                "type": "predict_chunk",
                "timestamp_ns": requested_timestamp_ns,
                "state": state_array,
                HEAD_IMAGE_KEY: np.asarray(images[HEAD_IMAGE_KEY]),
                HAND_IMAGE_KEY: np.asarray(images[HAND_IMAGE_KEY]),
            }
        )
        try:
            response_timestamp_ns = int(response["timestamp_ns"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise RuntimeError("hover ACT response has no valid timestamp_ns") from error
        if response_timestamp_ns != requested_timestamp_ns:
            raise RuntimeError(
                "hover ACT response timestamp mismatch: "
                f"requested={requested_timestamp_ns}, received={response_timestamp_ns}"
            )
        actions = np.asarray(response["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 6 or actions.shape[0] <= 0:
            raise RuntimeError(f"invalid hover action chunk shape: {actions.shape}")
        if not np.isfinite(actions).all():
            raise RuntimeError("hover ACT service returned non-finite actions")
        return actions, float(response.get("inference_ms", 0.0))

    def shutdown(self) -> None:
        self._request({"type": "shutdown"})

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "HoverActInferenceClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


__all__ = ["HoverActInferenceClient"]
