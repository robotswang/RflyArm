"""ACT execution lives exclusively in the LeRobot process.

The task supplies observation validation and checkpoint metadata. Neither
importing this module nor validating a checkpoint requires torch or LeRobot.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from .checkpoints import policy_config_directory
from .contract import (
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    STATE_KEY,
)
from .ipc import ProtocolError, bind_unix, recv_message, send_message


def _feature_shapes(features: Any, *, label: str) -> dict[str, tuple[int, ...]]:
    if not isinstance(features, dict):
        raise TypeError(f"ACT {label} features must be a dictionary")
    result: dict[str, tuple[int, ...]] = {}
    for name, feature in features.items():
        shape = getattr(feature, "shape", None)
        if shape is None:
            raise TypeError(f"ACT feature {name!r} does not define a shape")
        result[str(name)] = tuple(int(value) for value in shape)
    return result


def check_policy(
    config: Any,
    expected_inputs: dict[str, tuple[int, ...]],
    expected_outputs: dict[str, tuple[int, ...]],
) -> None:
    """Reject checkpoints that do not match this project's ROS/data schema."""

    if getattr(config, "type", None) != "act":
        raise TypeError(f"expected ACT checkpoint, got policy type {getattr(config, 'type', None)!r}")
    input_shapes = _feature_shapes(getattr(config, "input_features", None), label="input")
    output_shapes = _feature_shapes(getattr(config, "output_features", None), label="output")
    if input_shapes != expected_inputs:
        raise ValueError(f"ACT input contract mismatch: expected {expected_inputs}, got {input_shapes}")
    if output_shapes != expected_outputs:
        raise ValueError(
            f"ACT output contract mismatch: expected {expected_outputs}, got {output_shapes}"
        )
    if int(getattr(config, "chunk_size", 0)) <= 0:
        raise ValueError("ACT chunk_size must be positive")


def unpack_observation(
    message: dict[str, Any], validate_state: Callable[[Any], np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and return state, head RGB, and hand RGB arrays."""

    state = validate_state(message.get("state"))
    images: list[np.ndarray] = []
    for key in (HEAD_IMAGE_KEY, HAND_IMAGE_KEY):
        image = np.asarray(message.get(key))
        if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS):
            raise ValueError(f"{key} must have shape {(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)}")
        if image.dtype != np.uint8:
            raise ValueError(f"{key} must have dtype uint8, got {image.dtype}")
        images.append(np.ascontiguousarray(image))
    return state, images[0], images[1]


class ActService:
    """LeRobot inference and the shared local request/response protocol."""

    input_shapes: dict[str, tuple[int, ...]]
    output_shapes: dict[str, tuple[int, ...]]
    ping_metadata: dict[str, str] = {}
    label = "ACT"
    validate_state: Callable[[Any], np.ndarray]

    def __init__(self, checkpoint: Path, *, device: str, execute_steps: int) -> None:
        if execute_steps <= 0:
            raise ValueError("execute_steps must be positive")

        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.policies.utils import prepare_observation_for_inference

        self.torch = torch
        self.prepare_observation_for_inference = prepare_observation_for_inference
        self.checkpoint = checkpoint
        with policy_config_directory(self.checkpoint) as config_dir:
            config = PreTrainedConfig.from_pretrained(
                config_dir,
                cli_overrides=[f"--device={device}", f"--n_action_steps={int(execute_steps)}"],
            )
        check_policy(config, self.input_shapes, self.output_shapes)
        if execute_steps > int(config.chunk_size):
            raise ValueError(
                f"execute_steps={execute_steps} exceeds checkpoint chunk_size={config.chunk_size}"
            )
        self.config = config
        # LeRobot may safely downgrade an unavailable CUDA/MPS request to CPU.
        # Use that validated result everywhere rather than retaining the raw
        # CLI device string and creating a policy/processor mismatch.
        self.device = torch.device(config.device)
        self.execute_steps = int(execute_steps)
        policy_class = get_policy_class(config.type)
        self.policy = policy_class.from_pretrained(
            self.checkpoint,
            config=config,
            local_files_only=True,
            strict=True,
        ).to(self.device)
        self.policy.eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(self.checkpoint),
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self.reset()

    def reset(self) -> None:
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def predict_chunk(
        self,
        state: np.ndarray,
        head_rgb: np.ndarray,
        hand_rgb: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        observation = {
            STATE_KEY: state,
            HEAD_IMAGE_KEY: head_rgb,
            HAND_IMAGE_KEY: hand_rgb,
        }
        observation = self.prepare_observation_for_inference(observation, self.device)
        observation = self.preprocessor(observation)
        amp = (
            self.torch.autocast(device_type="cuda")
            if self.device.type == "cuda" and self.config.use_amp
            else nullcontext()
        )
        start = time.perf_counter()
        with self.torch.inference_mode(), amp:
            normalized = self.policy.predict_action_chunk(observation)
            actions = self.postprocessor(normalized)
        inference_ms = (time.perf_counter() - start) * 1000.0
        result = actions[0, : self.execute_steps].detach().cpu().numpy().astype(np.float32, copy=False)
        if result.shape != (self.execute_steps, 6):
            raise RuntimeError(f"unexpected ACT action chunk shape: {result.shape}")
        if not np.isfinite(result).all():
            raise RuntimeError("ACT produced non-finite actions")
        return result, inference_ms

    def handle(self, message: Any) -> tuple[dict[str, Any], bool]:
        if not isinstance(message, dict):
            raise ProtocolError("inference request must be a dictionary")
        message_type = message.get("type")
        if message_type == "ping":
            return (
                {
                    "ok": True,
                    "checkpoint": str(self.checkpoint),
                    **self.ping_metadata,
                    "policy_type": self.config.type,
                    "device": str(self.device),
                    "execute_steps": self.execute_steps,
                    "chunk_size": int(self.config.chunk_size),
                    "input_shapes": {key: list(shape) for key, shape in self.input_shapes.items()},
                    "output_shapes": {key: list(shape) for key, shape in self.output_shapes.items()},
                },
                False,
            )
        if message_type == "reset":
            self.reset()
            return {"ok": True}, False
        if message_type == "predict_chunk":
            state, head_rgb, hand_rgb = unpack_observation(message, self.validate_state)
            actions, inference_ms = self.predict_chunk(state, head_rgb, hand_rgb)
            return {
                "ok": True,
                "timestamp_ns": int(message.get("timestamp_ns", -1)),
                "actions": actions,
                "inference_ms": inference_ms,
            }, False
        if message_type == "shutdown":
            return {"ok": True, "shutdown": True}, True
        raise ProtocolError(f"unknown inference request type: {message_type!r}")


def serve(service: ActService, socket_path: str | Path) -> None:
    listener = bind_unix(socket_path)
    print(
        f"[{service.label}] ready: checkpoint={service.checkpoint} device={service.device} "
        f"execute_steps={service.execute_steps} socket={socket_path}",
        flush=True,
    )
    shutdown = False
    try:
        while not shutdown:
            connection, _ = listener.accept()
            with connection:
                while not shutdown:
                    try:
                        message = recv_message(connection)
                    except EOFError:
                        break
                    try:
                        response, shutdown = service.handle(message)
                    except Exception as error:
                        response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                    send_message(connection, response)
    finally:
        listener.close()
        path = Path(socket_path)
        if path.exists() and path.is_socket():
            path.unlink()
