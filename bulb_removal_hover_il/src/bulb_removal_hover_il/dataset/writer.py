"""Direct LeRobot writer for the hover ACT 18D/6D tensor contract."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PACKAGE_SRC = Path(__file__).resolve().parents[2]
if str(PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(PACKAGE_SRC))

from bulb_removal_hover_il.ipc import (
    ProtocolError,
    bind_unix,
    connect_unix,
    recv_message,
    send_message,
)
from bulb_removal_hover_il.schema import (
    ACTION_KEY,
    COLLECTION_PROFILE,
    DEFAULT_DATASET_NAME,
    DATASET_CONTRACT,
    DATASET_FPS,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_KEYS,
    IMAGE_WIDTH,
    ROBOT_TYPE,
    STATE_KEY,
    TASK_DESCRIPTION,
    is_incompatible_dataset_name,
    lerobot_features,
    validate_state_action_pair,
)


# The v2 identity is the measured-joint contract.  It is deliberately
# separated from the historical 12/12 rotor contract and from the discarded
# world-end-effector variant that once used the v2 directory name.  Feature
# names are checked as well as shapes so those variants cannot be resumed.
STATE_DIM = 18
ACTION_DIM = 6


@dataclass(slots=True)
class DatasetWriterService:
    root: Path
    repo_id: str
    fps: int = DATASET_FPS
    image_height: int = IMAGE_HEIGHT
    image_width: int = IMAGE_WIDTH
    resume: bool = False
    image_writer_threads: int = 4
    _dataset: Any = field(init=False, default=None, repr=False)
    _episode_open: bool = field(init=False, default=False, repr=False)
    _frames_in_episode: int = field(init=False, default=0, repr=False)

    @property
    def dataset(self):
        if self._dataset is None:
            self._dataset = self._open_dataset()
        return self._dataset

    def _validate_resume_metadata(self, expected: Mapping[str, Any]) -> None:
        """Check the on-disk feature contract before opening it for append.

        The legacy hover directory is a valid LeRobot dataset, so merely
        calling ``LeRobotDataset.resume`` does not protect the new collector:
        it could open a 12/12 dataset before the later shape check.  Inspect
        metadata first and fail before any append state is created.
        """

        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise RuntimeError(
                f"cannot resume dataset without metadata: {info_path}; "
                "choose a new v3 dataset root"
            )
        try:
            payload = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"unable to read dataset metadata {info_path}") from error
        if not isinstance(payload, Mapping):
            raise ValueError(f"dataset metadata must be an object: {info_path}")
        features = payload.get("features")
        if not isinstance(features, Mapping):
            raise ValueError(f"dataset metadata has no feature map: {info_path}")
        for key in (STATE_KEY, ACTION_KEY, *IMAGE_KEYS):
            feature = features.get(key)
            if not isinstance(feature, Mapping):
                raise ValueError(
                    f"existing dataset is missing feature {key!r}; "
                    "it is not a compatible hover 18D/6D dataset"
                )
            try:
                shape = tuple(int(value) for value in feature.get("shape", ()))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"existing dataset feature {key!r} has an invalid shape"
                ) from error
            expected_shape = tuple(expected[key]["shape"])
            if shape != expected_shape:
                raise ValueError(
                    "cannot resume legacy/incompatible hover dataset: "
                    f"feature {key!r} has shape {shape}, expected {expected_shape}. "
                    "Use a new v3 dataset root."
                )
            expected_names = expected[key].get("names")
            actual_names = feature.get("names")
            if actual_names != expected_names:
                raise ValueError(
                    "cannot resume legacy/incompatible hover dataset: "
                    f"feature {key!r} has names {actual_names!r}, "
                    f"expected {expected_names!r}. Use a new v3 dataset root."
                )

        robot_type = payload.get("robot_type")
        if robot_type != ROBOT_TYPE:
            raise ValueError(
                f"cannot resume dataset with robot_type={robot_type!r}; "
                f"expected {ROBOT_TYPE!r}"
            )

    def _open_dataset(self):
        self.root = Path(self.root).resolve()
        if is_incompatible_dataset_name(self.root.name):
            raise ValueError(
                f"refusing to use legacy/deprecated hover dataset root {self.root}; "
                "the current collector requires a writable v3 dataset name"
            )
        # Delay the optional LeRobot import until after the inexpensive local
        # contract checks above.  This makes accidental legacy-data use fail
        # deterministically even on a machine that has not installed LeRobot.
        from lerobot.configs import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.root.parent.mkdir(parents=True, exist_ok=True)
        if self.root.exists():
            if not self.resume:
                raise FileExistsError(
                    f"dataset root already exists: {self.root}; use --resume to append"
                )
            expected = lerobot_features(
                image_height=self.image_height, image_width=self.image_width
            )
            self._validate_resume_metadata(expected)
            dataset = LeRobotDataset.resume(
                repo_id=self.repo_id,
                root=self.root,
                image_writer_threads=self.image_writer_threads,
                streaming_encoding=False,
                rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=23, g=2),
            )
            if int(dataset.meta.info.fps) != self.fps:
                raise ValueError(
                    f"existing dataset fps is {dataset.meta.info.fps}, "
                    f"expected {self.fps}"
                )
            for key in (STATE_KEY, ACTION_KEY, *IMAGE_KEYS):
                feature = dataset.meta.features.get(key, {})
                if tuple(feature.get("shape", ())) != tuple(expected[key]["shape"]):
                    raise ValueError(
                        f"existing feature {key!r} has shape {feature.get('shape')}, "
                        f"expected {expected[key]['shape']}"
                    )
                expected_names = expected[key].get("names")
                if expected_names is not None and feature.get("names") != expected_names:
                    raise ValueError(
                        f"existing feature {key!r} has names {feature.get('names')!r}, "
                        f"expected {expected_names!r}; refusing mixed-contract resume"
                    )
            return dataset
        return LeRobotDataset.create(
            repo_id=self.repo_id,
            root=self.root,
            fps=self.fps,
            features=lerobot_features(
                image_height=self.image_height, image_width=self.image_width
            ),
            robot_type=ROBOT_TYPE,
            use_videos=True,
            streaming_encoding=False,
            image_writer_threads=self.image_writer_threads,
            metadata_buffer_size=1,
            rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=23, g=2),
        )

    def begin_episode(self) -> None:
        if self._episode_open:
            raise RuntimeError("an episode is already open")
        self._episode_open = True
        self._frames_in_episode = 0

    def _images(self, images: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if not isinstance(images, Mapping):
            raise ValueError("images must be a mapping")
        missing = [key for key in IMAGE_KEYS if key not in images]
        if missing:
            raise ValueError(f"missing image streams: {missing}")
        extra = [key for key in images if key not in IMAGE_KEYS]
        if extra:
            raise ValueError(f"unexpected image streams: {extra}")
        expected_shape = (self.image_height, self.image_width, IMAGE_CHANNELS)
        output: dict[str, np.ndarray] = {}
        for key in IMAGE_KEYS:
            image = np.asarray(images[key])
            if image.shape != expected_shape or image.dtype != np.uint8:
                raise ValueError(
                    f"{key} must be uint8 with shape {expected_shape}, "
                    f"got {image.dtype} with shape {image.shape}"
                )
            output[key] = np.ascontiguousarray(image)
        return output

    def add_frame(
        self,
        *,
        state: Any,
        action: Any,
        images: Mapping[str, Any],
        task: str = TASK_DESCRIPTION,
    ) -> None:
        if not self._episode_open:
            raise RuntimeError("begin_episode must be called before add_frame")
        state_shape = np.asarray(state).shape
        action_shape = np.asarray(action).shape
        if state_shape != (STATE_DIM,):
            raise ValueError(
                f"{DATASET_CONTRACT} state must have shape ({STATE_DIM},), got {state_shape}"
            )
        if action_shape != (ACTION_DIM,):
            raise ValueError(
                f"{DATASET_CONTRACT} action must have shape ({ACTION_DIM},), got {action_shape}"
            )
        state_array, action_array = validate_state_action_pair(state, action)
        frame = {
            STATE_KEY: state_array,
            ACTION_KEY: action_array,
            "task": task,
        }
        frame.update(self._images(images))
        self.dataset.add_frame(frame)
        self._frames_in_episode += 1

    def commit_episode(self) -> int:
        if not self._episode_open or self._frames_in_episode <= 0:
            raise RuntimeError("cannot commit an empty or unopened episode")
        episode_index = int(self.dataset.meta.total_episodes)
        self.dataset.save_episode()
        self._episode_open = False
        self._frames_in_episode = 0
        return episode_index

    def abort_episode(self) -> None:
        if self._episode_open and self._dataset is not None:
            self.dataset.clear_episode_buffer()
        self._episode_open = False
        self._frames_in_episode = 0

    def finalize(self) -> None:
        if self._dataset is None:
            return
        if self._episode_open:
            self.abort_episode()
        self.dataset.finalize()

    def handle(self, message: dict[str, Any]) -> dict[str, Any]:
        message_type = message.get("type")
        if message_type == "begin_episode":
            self.begin_episode()
            return {"ok": True}
        if message_type == "frame":
            self.add_frame(
                state=message["state"],
                action=message["action"],
                images=message["images"],
                task=message.get("task", TASK_DESCRIPTION),
            )
            return {"ok": True}
        if message_type == "commit_episode":
            return {"ok": True, "episode_index": self.commit_episode()}
        if message_type == "abort_episode":
            self.abort_episode()
            return {"ok": True}
        if message_type == "finalize":
            self.finalize()
            return {"ok": True, "finalized": True}
        if message_type == "ping":
            return {
                "ok": True,
                "dataset_contract": DATASET_CONTRACT,
                "collection_profile": COLLECTION_PROFILE,
                "robot_type": ROBOT_TYPE,
                "episodes": int(self.dataset.meta.total_episodes),
            }
        raise ProtocolError(f"unknown writer message type: {message_type!r}")

    def serve(self, socket_path: str | Path) -> None:
        listener = bind_unix(socket_path)
        try:
            while True:
                connection, _ = listener.accept()
                with connection:
                    while True:
                        try:
                            message = recv_message(connection)
                        except EOFError:
                            break
                        try:
                            response = self.handle(message)
                        except Exception as error:
                            response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                        send_message(connection, response)
                        if response.get("finalized"):
                            return
        finally:
            listener.close()
            socket_path = Path(socket_path)
            if socket_path.exists() and socket_path.is_socket():
                socket_path.unlink()


class DatasetWriterClient:
    def __init__(self, socket_path: str | Path, *, timeout_s: float = 120.0) -> None:
        self.connection = connect_unix(socket_path, timeout_s=timeout_s)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        send_message(self.connection, payload)
        response = recv_message(self.connection)
        if not isinstance(response, dict) or not response.get("ok"):
            detail = response.get("error") if isinstance(response, dict) else repr(response)
            raise RuntimeError(f"hover writer rejected request: {detail}")
        return response

    def begin_episode(self) -> None:
        self._request({"type": "begin_episode"})

    def ping(self) -> dict[str, Any]:
        response = self._request({"type": "ping"})
        if response.get("dataset_contract") != DATASET_CONTRACT:
            raise RuntimeError(
                "hover writer contract mismatch: "
                f"expected {DATASET_CONTRACT!r}, got {response.get('dataset_contract')!r}"
            )
        if response.get("robot_type") != ROBOT_TYPE:
            raise RuntimeError(
                "hover writer robot_type mismatch: "
                f"expected {ROBOT_TYPE!r}, got {response.get('robot_type')!r}"
            )
        if response.get("collection_profile") != COLLECTION_PROFILE:
            raise RuntimeError(
                "hover writer collection profile mismatch: "
                f"expected {COLLECTION_PROFILE!r}, "
                f"got {response.get('collection_profile')!r}"
            )
        return response

    def add_frame(self, state, action, images, *, task: str) -> None:
        self._request(
            {
                "type": "frame",
                "state": state,
                "action": action,
                "images": dict(images),
                "task": task,
            }
        )

    def commit_episode(self) -> int:
        return int(self._request({"type": "commit_episode"})["episode_index"])

    def abort_episode(self) -> None:
        self._request({"type": "abort_episode"})

    def finalize(self) -> None:
        self._request({"type": "finalize"})

    def close(self) -> None:
        self.connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve a hover LeRobot dataset writer")
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", default=f"local/{DEFAULT_DATASET_NAME}")
    parser.add_argument("--fps", type=int, default=DATASET_FPS)
    parser.add_argument("--image-height", type=int, default=IMAGE_HEIGHT)
    parser.add_argument("--image-width", type=int, default=IMAGE_WIDTH)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    service = DatasetWriterService(
        root=args.root,
        repo_id=args.repo_id,
        fps=args.fps,
        image_height=args.image_height,
        image_width=args.image_width,
        resume=args.resume,
    )
    try:
        service.serve(args.socket)
    except KeyboardInterrupt:
        print("[IL] hover writer interrupted; finalizing dataset")
    finally:
        service.finalize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
