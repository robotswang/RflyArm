"""ROS adapter loaded only by the Humble deployment process."""

from __future__ import annotations

import json

import numpy as np
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, TOPICS

from ..ros_observation import HAND_CAMERA_TOPIC, HEAD_CAMERA_TOPIC, LatestHoverFrameJoiner, build_state
from ..schema import HAND_IMAGE_KEY, HEAD_IMAGE_KEY, validate_state

# Exact timestamp pairing is the primary contract.  A single 50 Hz period is
# allowed only as an explicitly reported camera fallback for degraded peers.
MAX_CAMERA_AGE_NS = 20_000_000
MAX_PENDING_OBSERVATIONS = 32
# Match the hover bridge's exact-timestamp history.  Deployment keeps only
# the newest complete observation, but a larger DDS queue prevents a short
# inference/GPU stall from dropping every stream at the same timestamp.
SYNC_STATE_QUEUE_DEPTH = 128
CAMERA_QUEUE_DEPTH = 32


class DeploymentNode(Node):
    def __init__(self, hover_position: tuple[float, float, float]) -> None:
        super().__init__("rflyarm_hover_act_deployment")
        self.hover_position = tuple(float(value) for value in hover_position)
        state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=SYNC_STATE_QUEUE_DEPTH,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        command_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.command_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        camera_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=CAMERA_QUEUE_DEPTH,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.joiner = LatestHoverFrameJoiner(
            max_image_age_ns=MAX_CAMERA_AGE_NS,
            max_pending=MAX_PENDING_OBSERVATIONS,
        )
        self.progress_deg: float | None = None
        self.error: BaseException | None = None
        self.fallback_image_pairs = 0
        self.max_image_age_ns = 0
        self.joint_publisher = self.create_publisher(JointState, TOPICS.joint_command, command_qos)
        self.create_subscription(PoseStamped, TOPICS.drone_pose, self._pose, state_qos)
        self.create_subscription(TwistStamped, TOPICS.drone_velocity, self._velocity, state_qos)
        self.create_subscription(JointState, TOPICS.joint_states, self._joints, state_qos)
        self.create_subscription(Image, HEAD_CAMERA_TOPIC, self._head, camera_qos)
        self.create_subscription(Image, HAND_CAMERA_TOPIC, self._hand, camera_qos)
        self.create_subscription(
            String,
            TOPICS.task_state,
            self._task_state,
            DEFAULT_PUBLISH_CONFIG.state_queue_depth,
        )

    def _safe(self, callback, *values) -> None:
        try:
            callback(*values)
        except BaseException as error:
            self.error = error

    def _pose(self, message: PoseStamped) -> None:
        self._safe(self.joiner.add_pose, message)

    def _joints(self, message: JointState) -> None:
        self._safe(self.joiner.add_joint, message)

    def _velocity(self, message: TwistStamped) -> None:
        self._safe(self.joiner.add_velocity, message)

    def _head(self, message: Image) -> None:
        self._safe(
            self.joiner.add_image,
            HEAD_IMAGE_KEY,
            message,
        )

    def _hand(self, message: Image) -> None:
        self._safe(
            self.joiner.add_image,
            HAND_IMAGE_KEY,
            message,
        )

    def _task_state(self, message: String) -> None:
        try:
            payload = json.loads(message.data)
            progress = float(payload.get("progress_deg"))
        except (TypeError, ValueError, json.JSONDecodeError):
            return
        if np.isfinite(progress):
            self.progress_deg = progress

    def pop_observation(self):
        ready = self.joiner.pop_latest_ready()
        if ready is None:
            return None
        if self.joiner.last_used_fallback:
            self.fallback_image_pairs += 1
        self.max_image_age_ns = max(self.max_image_age_ns, int(self.joiner.last_image_age_ns))
        timestamp_ns, pose, joints, velocity, images = ready
        state = build_state(
            pose,
            joints,
            hover_position=self.hover_position,
            velocity_message=velocity,
        )
        return timestamp_ns, validate_state(state), images
