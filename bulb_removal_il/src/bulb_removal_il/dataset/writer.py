"""Direct LeRobot v3 writer served over a local Unix socket."""

from __future__ import annotations

import argparse
import socket
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bulb_removal_il.schema import (
    ACTION_KEY,
    DATASET_FPS,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_KEYS,
    IMAGE_WIDTH,
    STATE_KEY,
    TASK_DESCRIPTION,
    lerobot_features,
    validate_action,
    validate_state,
)
from bulb_removal_il.ipc import ProtocolError, bind_unix, connect_unix, recv_message, send_message


@dataclass(slots=True)
class DatasetWriterService:
    """Own one LeRobotDataset and accept only validated successful episodes."""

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

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self._dataset = None
        self._episode_open = False
        self._frames_in_episode = 0

    @property
    def dataset(self):
        if self._dataset is None:
            self._dataset = self._open_dataset()
        return self._dataset

    def _open_dataset(self):
        from lerobot.configs import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.root.parent.mkdir(parents=True, exist_ok=True)
        if self.root.exists():
            if not self.resume:
                raise FileExistsError(
                    f"dataset root already exists: {self.root}; use --resume to append explicitly"
                )
            dataset = LeRobotDataset.resume(
                repo_id=self.repo_id,
                root=self.root,
                image_writer_threads=self.image_writer_threads,
                streaming_encoding=False,
                rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=23, g=2),
            )
            if int(dataset.meta.info.fps) != self.fps:
                raise ValueError(
                    "existing dataset fps is "
                    f"{dataset.meta.info.fps}, requested {self.fps}; refusing to append"
                )
            for image_key in IMAGE_KEYS:
                image_feature = dataset.meta.features.get(image_key, {})
                if tuple(image_feature.get("shape", ())) != (
                    self.image_height,
                    self.image_width,
                    IMAGE_CHANNELS,
                ):
                    raise ValueError(
                        f"existing dataset image feature {image_key!r} has shape "
                        f"{image_feature.get('shape')}, requested "
                        f"{(self.image_height, self.image_width, IMAGE_CHANNELS)}"
                    )
            return dataset
        return LeRobotDataset.create(
            repo_id=self.repo_id,
            root=self.root,
            fps=self.fps,
            features=lerobot_features(image_height=self.image_height, image_width=self.image_width),
            robot_type="rflyarm",
            use_videos=True,
            # Do not use streaming encoding: its backpressure can drop frames,
            # which would violate the action/video alignment contract.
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

    def _validated_images(self, images: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if not isinstance(images, Mapping):
            raise ValueError("images must be a mapping from LeRobot image keys to RGB arrays")
        missing = [image_key for image_key in IMAGE_KEYS if image_key not in images]
        if missing:
            raise ValueError(f"missing image stream(s): {missing}")
        extra = sorted(str(image_key) for image_key in images if image_key not in IMAGE_KEYS)
        if extra:
            raise ValueError(f"unexpected image stream(s): {extra}")
        expected_shape = (self.image_height, self.image_width, IMAGE_CHANNELS)
        validated: dict[str, np.ndarray] = {}
        for image_key in IMAGE_KEYS:
            image_array = np.asarray(images[image_key])
            if image_array.shape != expected_shape:
                raise ValueError(f"{image_key} must have shape {expected_shape}, got {image_array.shape}")
            if image_array.dtype != np.uint8:
                raise ValueError(f"{image_key} must be uint8, got {image_array.dtype}")
            validated[image_key] = np.ascontiguousarray(image_array)
        return validated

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
        state_array = validate_state(state)
        action_array = validate_action(action)
        image_arrays = self._validated_images(images)
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        frame = {
            STATE_KEY: state_array,
            ACTION_KEY: action_array,
            "task": task,
        }
        frame.update(image_arrays)
        self.dataset.add_frame(frame)
        self._frames_in_episode += 1

    def commit_episode(self) -> int:
        if not self._episode_open:
            raise RuntimeError("no open episode to commit")
        if self._frames_in_episode == 0:
            raise RuntimeError("refusing to save an empty episode")
        episode_index = int(self.dataset.meta.total_episodes)
        self.dataset.save_episode()
        self._episode_open = False
        self._frames_in_episode = 0
        return episode_index

    def abort_episode(self) -> None:
        if self._episode_open:
            # Do not instantiate an empty dataset merely because a caller
            # opened then aborted an episode before sending any frames.
            if self._dataset is not None:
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
            return {"ok": True, "episodes": int(self.dataset.meta.total_episodes)}
        raise ProtocolError(f"unknown message type: {message_type!r}")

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
                        except Exception as error:  # Return an error without killing a long collection run.
                            response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                        send_message(connection, response)
                        if response.get("finalized"):
                            return
        finally:
            listener.close()
            socket_file = Path(socket_path)
            if socket_file.exists() and socket_file.is_socket():
                socket_file.unlink()


class DatasetWriterClient:
    """Synchronous client used by the measured ROS recorder."""

    def __init__(self, socket_path: str | Path, *, timeout_s: float = 120.0) -> None:
        self.connection = connect_unix(socket_path, timeout_s=timeout_s)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        send_message(self.connection, payload)
        response = recv_message(self.connection)
        if not isinstance(response, dict) or not response.get("ok"):
            detail = response.get("error") if isinstance(response, dict) else repr(response)
            raise RuntimeError(f"LeRobot writer rejected request: {detail}")
        return response

    def begin_episode(self) -> None:
        self._request({"type": "begin_episode"})

    def add_frame(
        self,
        state: np.ndarray,
        action: np.ndarray,
        images: Mapping[str, np.ndarray],
        *,
        task: str,
    ) -> None:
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

    def __enter__(self) -> "DatasetWriterClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve a local LeRobot v3 dataset writer.")
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--repo-id",
        default="local/rflyarm_bulb_remove_once",
    )
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--image-width", type=int, default=640)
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
        print("[IL] writer interrupted; finalizing dataset")
    finally:
        service.finalize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
