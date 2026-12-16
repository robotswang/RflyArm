"""ROS 2 publication for the Rflyarm RGB-D camera."""

from __future__ import annotations

import numpy as np

from simulation.ros.bootstrap import ensure_isaac_ros_python_path


ensure_isaac_ros_python_path()

from builtin_interfaces.msg import Time
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from simulation.ros.contract import (
    DEFAULT_PUBLISH_CONFIG,
    FRAMES,
    TOPICS,
    validate_positive_rate,
)

# Keep the old module-level names as compatibility aliases for downstream
# users, while making the shared ROS contract the single source of truth.
DEPTH_CAMERA_FRAME = FRAMES.depth_camera_optical
COLOR_IMAGE_TOPIC = TOPICS.color_image
COLOR_CAMERA_INFO_TOPIC = TOPICS.color_camera_info
DEPTH_IMAGE_TOPIC = TOPICS.depth_image
DEPTH_CAMERA_INFO_TOPIC = TOPICS.depth_camera_info


class DepthCameraRos2Publisher:
    """Publish each newly rendered camera frame using ROS sensor-data QoS."""

    def __init__(
        self,
        node,
        camera,
        publish_hz: float = DEFAULT_PUBLISH_CONFIG.camera_hz,
        topic_prefix: str | None = None,
        frame_id: str = DEPTH_CAMERA_FRAME,
        queue_depth: int | None = None,
        reliability: ReliabilityPolicy | str = ReliabilityPolicy.BEST_EFFORT,
    ) -> None:
        self.camera = camera
        prefix = TOPICS.color_image.rsplit("/color/image_raw", 1)[0] if topic_prefix is None else topic_prefix
        prefix = "/" + prefix.strip("/")
        if prefix == "/":
            raise ValueError("camera topic_prefix must not be empty")
        self.color_image_topic = f"{prefix}/color/image_raw"
        self.depth_image_topic = f"{prefix}/depth/image_raw"
        self.color_camera_info_topic = f"{prefix}/color/camera_info"
        self.depth_camera_info_topic = f"{prefix}/depth/camera_info"
        self.frame_id = str(frame_id)
        self.publish_period = 1.0 / validate_positive_rate(
            publish_hz, "camera_publish_hz"
        )
        self.publish_accumulator = 0.0
        self.last_frame = -1
        # Intrinsics do not change while the runtime camera is alive.  Keep
        # their host-side representation so only the first frame pays this
        # small GPU→CPU transfer.
        self._intrinsic_k = None
        self._intrinsic_p = None

        effective_queue_depth = (
            DEFAULT_PUBLISH_CONFIG.camera_queue_depth
            if queue_depth is None
            else int(queue_depth)
        )
        if effective_queue_depth < 1:
            raise ValueError("camera queue depth must be a positive integer")
        if isinstance(reliability, str):
            reliability_name = reliability.strip().lower().replace("-", "_")
            reliability_values = {
                "best_effort": ReliabilityPolicy.BEST_EFFORT,
                "besteffort": ReliabilityPolicy.BEST_EFFORT,
                "reliable": ReliabilityPolicy.RELIABLE,
            }
            try:
                effective_reliability = reliability_values[reliability_name]
            except KeyError as error:
                raise ValueError(
                    "camera reliability must be 'best_effort' or 'reliable'"
                ) from error
        elif isinstance(reliability, ReliabilityPolicy):
            effective_reliability = reliability
        else:
            raise ValueError(
                "camera reliability must be a ReliabilityPolicy or string"
            )
        camera_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=effective_queue_depth,
            reliability=effective_reliability,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.color_image_publisher = node.create_publisher(
            Image, self.color_image_topic, camera_qos
        )
        self.depth_image_publisher = node.create_publisher(
            Image, self.depth_image_topic, camera_qos
        )
        self.color_camera_info_publisher = node.create_publisher(
            CameraInfo, self.color_camera_info_topic, camera_qos
        )
        self.depth_camera_info_publisher = node.create_publisher(
            CameraInfo, self.depth_camera_info_topic, camera_qos
        )

    @staticmethod
    def _stamp(sim_time_ns: int) -> Time:
        stamp = Time()
        stamp.sec = int(sim_time_ns // 1_000_000_000)
        stamp.nanosec = int(sim_time_ns % 1_000_000_000)
        return stamp

    def update(self, sim_time_ns: int, dt: float) -> None:
        """Publish at the configured rate, skipping duplicate render frames."""

        self.publish_accumulator += max(float(dt), 0.0)
        if self.publish_accumulator < self.publish_period:
            return
        requests = self._subscriber_requests()
        if not any(requests):
            self.publish_accumulator %= self.publish_period
            return
        if self._publish_latest_frame(int(sim_time_ns), requests=requests):
            self.publish_accumulator %= self.publish_period

    def _has_subscribers(self) -> bool:
        return any(self._subscriber_requests())

    def _subscriber_requests(self) -> tuple[bool, bool, bool, bool]:
        """Return requested ``(color, depth, color_info, depth_info)`` streams."""

        return (
            self.color_image_publisher.get_subscription_count() > 0,
            self.depth_image_publisher.get_subscription_count() > 0,
            self.color_camera_info_publisher.get_subscription_count() > 0,
            self.depth_camera_info_publisher.get_subscription_count() > 0,
        )

    def _publish_latest_frame(
        self,
        sim_time_ns: int,
        *,
        requests: tuple[bool, bool, bool, bool] | None = None,
    ) -> bool:
        if requests is None:
            requests = self._subscriber_requests()
        (
            color_requested,
            depth_requested,
            color_info_requested,
            depth_info_requested,
        ) = requests
        if not any(requests):
            return False

        camera_data = self.camera.data
        frame = int(self.camera.frame.torch[0].item())
        if frame == self.last_frame:
            return False

        output = camera_data.output if color_requested or depth_requested else None
        rgb = None
        depth = None
        if color_requested:
            if output is None or "rgb" not in output:
                raise RuntimeError("Depth camera must provide an 'rgb' output")
            rgb_tensor = output["rgb"].torch[0]
            rgb = np.ascontiguousarray(
                rgb_tensor.detach().cpu().numpy(), dtype=np.uint8
            )
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise RuntimeError(f"Unexpected RGB image shape: {rgb.shape}")

        if depth_requested:
            if output is None or "distance_to_image_plane" not in output:
                raise RuntimeError(
                    "Depth camera must provide a 'distance_to_image_plane' output"
                )
            depth_tensor = output["distance_to_image_plane"].torch[0]
            if depth_tensor.ndim == 3 and depth_tensor.shape[-1] == 1:
                depth_tensor = depth_tensor[..., 0]
            depth = np.ascontiguousarray(
                depth_tensor.detach().cpu().numpy(), dtype=np.float32
            )
            if depth.ndim != 2:
                raise RuntimeError(f"Unexpected depth image shape: {depth.shape}")

        if rgb is not None and depth is not None and rgb.shape[:2] != depth.shape:
            raise RuntimeError(
                f"RGB/depth resolution mismatch: {rgb.shape[:2]} != {depth.shape}"
            )

        image_shape = getattr(camera_data, "image_shape", None)
        if image_shape is None:
            if depth is not None:
                image_shape = depth.shape
            elif rgb is not None:
                image_shape = rgb.shape[:2]
            else:
                image_shape = (
                    getattr(self.camera.cfg, "height", None),
                    getattr(self.camera.cfg, "width", None),
                )
        if (
            not isinstance(image_shape, (tuple, list))
            or len(image_shape) != 2
            or any(value is None for value in image_shape)
        ):
            raise RuntimeError(f"Camera image shape is unavailable: {image_shape!r}")
        height, width = (int(image_shape[0]), int(image_shape[1]))
        if rgb is not None and rgb.shape[:2] != (height, width):
            raise RuntimeError(
                f"Unexpected RGB image shape: {rgb.shape}; expected {(height, width)}"
            )
        if depth is not None and depth.shape != (height, width):
            raise RuntimeError(
                f"Unexpected depth image shape: {depth.shape}; expected {(height, width)}"
            )

        if (color_info_requested or depth_info_requested) and self._intrinsic_k is None:
            intrinsic = (
                camera_data.intrinsic_matrices.torch[0].detach().cpu().numpy()
            )
            if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
                raise RuntimeError(
                    f"Unexpected camera intrinsic matrix: shape={intrinsic.shape}"
                )
            if intrinsic[0, 0] <= 0.0 or intrinsic[1, 1] <= 0.0:
                raise RuntimeError(f"Invalid camera focal lengths: {intrinsic}")
            self._intrinsic_k = intrinsic.reshape(-1).astype(float).tolist()
            self._intrinsic_p = [
                float(intrinsic[0, 0]),
                0.0,
                float(intrinsic[0, 2]),
                0.0,
                0.0,
                float(intrinsic[1, 1]),
                float(intrinsic[1, 2]),
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
            ]

        stamp = self._stamp(sim_time_ns)

        if color_requested:
            color_image = Image()
            color_image.header.stamp = stamp
            color_image.header.frame_id = self.frame_id
            color_image.height = height
            color_image.width = width
            color_image.encoding = "rgb8"
            color_image.is_bigendian = False
            color_image.step = width * 3
            color_image.data = rgb.tobytes()

        if depth_requested:
            depth_image = Image()
            depth_image.header.stamp = stamp
            depth_image.header.frame_id = self.frame_id
            depth_image.height = height
            depth_image.width = width
            depth_image.encoding = "32FC1"
            depth_image.is_bigendian = False
            depth_image.step = width * np.dtype(np.float32).itemsize
            depth_image.data = depth.tobytes()

        def make_camera_info() -> CameraInfo:
            info = CameraInfo()
            info.header.stamp = stamp
            info.header.frame_id = self.frame_id
            info.height = height
            info.width = width
            info.distortion_model = "plumb_bob"
            info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
            info.k = list(self._intrinsic_k)
            info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            info.p = list(self._intrinsic_p)
            return info

        color_info = make_camera_info() if color_info_requested else None
        depth_info = make_camera_info() if depth_info_requested else None

        # ROS 2 Python messages own host-memory byte arrays.  The copies above
        # are therefore required at this boundary, but occur only for each
        # requested stream on a new rendered frame, never per physics step.
        if color_requested:
            self.color_image_publisher.publish(color_image)
        if depth_requested:
            self.depth_image_publisher.publish(depth_image)
        if color_info is not None:
            self.color_camera_info_publisher.publish(color_info)
        if depth_info is not None:
            self.depth_camera_info_publisher.publish(depth_info)
        self.last_frame = frame
        return True
