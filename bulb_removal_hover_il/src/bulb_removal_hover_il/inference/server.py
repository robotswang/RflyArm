"""Serve a hover ACT v2 checkpoint with 18-D state and 6-D action to ROS."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import socket
import time
from typing import Any

import numpy as np

from ..ipc import ProtocolError, bind_unix, recv_message, send_message
from ..schema import (
    ACTION_KEY,
    ACTION_NAMES,
    DATASET_CONTRACT,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    ROBOT_TYPE,
    STATE_KEY,
    STATE_NAMES,
    validate_state,
)

REQUIRED_CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "train_config.json",
)
EXPECTED_INPUT_SHAPES = {
    HEAD_IMAGE_KEY: (IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH),
    HAND_IMAGE_KEY: (IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH),
    STATE_KEY: (18,),
}
EXPECTED_OUTPUT_SHAPES = {ACTION_KEY: (6,)}


def validate_checkpoint_dataset_contract(checkpoint: Path) -> None:
    """Reject shape-compatible checkpoints trained with older action semantics."""

    train_config_path = checkpoint / "train_config.json"
    try:
        train_config = json.loads(train_config_path.read_text(encoding="utf-8"))
        dataset_root = Path(train_config["dataset"]["root"]).expanduser()
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(
            f"checkpoint does not identify its hover v2 training dataset: {train_config_path}"
        ) from error

    info_path = dataset_root / "meta" / "info.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            "cannot verify checkpoint action semantics because its training "
            f"dataset metadata is unavailable: {info_path}"
        ) from error

    if info.get("robot_type") != ROBOT_TYPE:
        raise ValueError(
            f"checkpoint dataset robot_type must be {ROBOT_TYPE!r}, "
            f"got {info.get('robot_type')!r}"
        )
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError(f"checkpoint dataset has no feature metadata: {info_path}")
    expected = {
        STATE_KEY: ((18,), list(STATE_NAMES)),
        ACTION_KEY: ((6,), list(ACTION_NAMES)),
    }
    for key, (expected_shape, expected_names) in expected.items():
        feature = features.get(key)
        if not isinstance(feature, dict):
            raise ValueError(f"checkpoint dataset is missing feature {key!r}")
        try:
            shape = tuple(int(value) for value in feature.get("shape", ()))
        except (TypeError, ValueError) as error:
            raise ValueError(f"checkpoint dataset feature {key!r} has an invalid shape") from error
        if shape != expected_shape or feature.get("names") != expected_names:
            raise ValueError(
                f"checkpoint dataset feature {key!r} does not match hover v2: "
                f"shape={shape}, names={feature.get('names')!r}"
            )


def resolve_checkpoint(path: str | Path) -> Path:
    """Resolve a pretrained-model directory or training output directory."""

    requested = Path(path).expanduser()
    candidates = (
        requested,
        requested / "pretrained_model",
        requested / "checkpoints" / "last" / "pretrained_model",
    )
    for candidate in candidates:
        if candidate.is_dir() and all(
            (candidate / name).is_file() for name in REQUIRED_CHECKPOINT_FILES
        ):
            return candidate.resolve(strict=True)
    missing = {
        str(candidate): [
            name for name in REQUIRED_CHECKPOINT_FILES if not (candidate / name).is_file()
        ]
        for candidate in candidates
    }
    raise FileNotFoundError(
        f"no complete hover ACT pretrained model found for {requested}: {missing}"
    )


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


def validate_policy_contract(config: Any) -> None:
    """Reject checkpoints that do not match the hover v2 tensor contract."""

    if getattr(config, "type", None) != "act":
        raise TypeError(f"expected ACT checkpoint, got {getattr(config, 'type', None)!r}")
    input_shapes = _feature_shapes(getattr(config, "input_features", None), label="input")
    output_shapes = _feature_shapes(getattr(config, "output_features", None), label="output")
    if input_shapes != EXPECTED_INPUT_SHAPES:
        raise ValueError(
            f"hover ACT input contract mismatch: expected {EXPECTED_INPUT_SHAPES}, got {input_shapes}"
        )
    if output_shapes != EXPECTED_OUTPUT_SHAPES:
        raise ValueError(
            f"hover ACT output contract mismatch: expected {EXPECTED_OUTPUT_SHAPES}, got {output_shapes}"
        )
    if int(getattr(config, "chunk_size", 0)) <= 0:
        raise ValueError("ACT chunk_size must be positive")


def validate_observation_payload(message: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = validate_state(message.get("state"))
    images: list[np.ndarray] = []
    expected_shape = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)
    for key in (HEAD_IMAGE_KEY, HAND_IMAGE_KEY):
        image = np.asarray(message.get(key))
        if image.shape != expected_shape:
            raise ValueError(f"{key} must have shape {expected_shape}")
        if image.dtype != np.uint8:
            raise ValueError(f"{key} must have dtype uint8, got {image.dtype}")
        images.append(np.ascontiguousarray(image))
    return state, images[0], images[1]


class HoverActInferenceService:
    """Load one v2 ACT policy and return receding-horizon action chunks."""

    def __init__(self, checkpoint: str | Path, *, device: str = "cuda", execute_steps: int = 20) -> None:
        if execute_steps <= 0:
            raise ValueError("execute_steps must be positive")

        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.policies.utils import prepare_observation_for_inference

        self.torch = torch
        self.prepare_observation_for_inference = prepare_observation_for_inference
        self.checkpoint = resolve_checkpoint(checkpoint)
        validate_checkpoint_dataset_contract(self.checkpoint)
        config = PreTrainedConfig.from_pretrained(
            self.checkpoint,
            cli_overrides=[f"--device={device}", f"--n_action_steps={int(execute_steps)}"],
        )
        validate_policy_contract(config)
        if execute_steps > int(config.chunk_size):
            raise ValueError(
                f"execute_steps={execute_steps} exceeds checkpoint chunk_size={config.chunk_size}"
            )
        self.config = config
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
        result = (
            actions[0, : self.execute_steps]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        if result.shape != (self.execute_steps, 6):
            raise RuntimeError(f"unexpected hover ACT action chunk shape: {result.shape}")
        if not np.isfinite(result).all():
            raise RuntimeError("hover ACT produced non-finite actions")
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
                    "dataset_contract": DATASET_CONTRACT,
                    "robot_type": ROBOT_TYPE,
                    "policy_type": self.config.type,
                    "device": str(self.device),
                    "execute_steps": self.execute_steps,
                    "chunk_size": int(self.config.chunk_size),
                    "input_shapes": {key: list(shape) for key, shape in EXPECTED_INPUT_SHAPES.items()},
                    "output_shapes": {key: list(shape) for key, shape in EXPECTED_OUTPUT_SHAPES.items()},
                },
                False,
            )
        if message_type == "reset":
            self.reset()
            return {"ok": True}, False
        if message_type == "predict_chunk":
            state, head_rgb, hand_rgb = validate_observation_payload(message)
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


def serve(service: HoverActInferenceService, socket_path: str | Path) -> None:
    listener = bind_unix(socket_path)
    print(
        f"[HOVER ACT] ready: checkpoint={service.checkpoint} device={service.device} "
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execute-steps", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    service = HoverActInferenceService(
        args.checkpoint,
        device=args.device,
        execute_steps=args.execute_steps,
    )
    try:
        serve(service, args.socket)
    except KeyboardInterrupt:
        return 130
    except socket.error as error:
        raise RuntimeError(f"hover ACT inference socket failed: {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
