"""Serve a local ACT checkpoint to the ROS 2 deployment process.

This process deliberately runs inside the Python 3.12 ``lerobot`` Conda
environment.  ROS Humble remains in a separate Python 3.10 process and sends
synchronized NumPy observations over a mode-0600 Unix-domain socket.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
from typing import Any

import numpy as np

from learning.il_common.act import ActService, check_policy, serve, unpack_observation
from learning.il_common.checkpoints import MODEL_FILES, find_checkpoint, validate_dataset_contract
from ..schema import (
    ACTION_KEY,
    ACTION_NAMES,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    STATE_KEY,
    STATE_NAMES,
    validate_state,
)

ROBOT_TYPE = "rflyarm"
REQUIRED_CHECKPOINT_FILES = MODEL_FILES
EXPECTED_INPUT_SHAPES = {
    HEAD_IMAGE_KEY: (IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH),
    HAND_IMAGE_KEY: (IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH),
    STATE_KEY: (len(STATE_NAMES),),
}
EXPECTED_OUTPUT_SHAPES = {ACTION_KEY: (len(ACTION_NAMES),)}


def resolve_checkpoint(path: str | Path) -> Path:
    return find_checkpoint(path, REQUIRED_CHECKPOINT_FILES)


def validate_checkpoint_dataset_contract(checkpoint: Path) -> None:
    validate_dataset_contract(
        checkpoint, robot_type=ROBOT_TYPE, state_names=STATE_NAMES, required=False
    )


def validate_policy_contract(config: Any) -> None:
    check_policy(config, EXPECTED_INPUT_SHAPES, EXPECTED_OUTPUT_SHAPES)


def validate_observation_payload(message: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return unpack_observation(message, validate_state)


class ActInferenceService(ActService):
    input_shapes = EXPECTED_INPUT_SHAPES
    output_shapes = EXPECTED_OUTPUT_SHAPES
    validate_state = staticmethod(validate_state)

    def __init__(self, checkpoint: str | Path, *, device: str = "cuda", execute_steps: int = 50) -> None:
        model = resolve_checkpoint(checkpoint)
        validate_checkpoint_dataset_contract(model)
        super().__init__(model, device=device, execute_steps=execute_steps)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execute-steps", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    service = ActInferenceService(
        args.checkpoint,
        device=args.device,
        execute_steps=args.execute_steps,
    )
    try:
        serve(service, args.socket)
    except KeyboardInterrupt:
        return 130
    except socket.error as error:
        raise RuntimeError(f"ACT inference socket failed: {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
