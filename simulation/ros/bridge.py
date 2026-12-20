"""ROS 2 message bridge for flight, arm, gripper, task, clock and camera state."""

from __future__ import annotations

import math


from simulation.ros.bootstrap import ensure_isaac_ros_python_path


ensure_isaac_ros_python_path()

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

from simulation.robot.arm_motion import ArmCartesianMotion
from simulation.ros.contract import (
    DEFAULT_PUBLISH_CONFIG,
    GRIPPER_COMMAND_NAME,
    ROS_NODE_NAME,
    TOPICS,
    validate_positive_rate,
)
from simulation.ros.depth_camera_publisher import DepthCameraRos2Publisher
from simulation.ros.task_interface import TaskInterface


from simulation.ros.commands import CommandCallbacks
from simulation.ros.publishers import StatePublishers


class RflyarmRos2Bridge(CommandCallbacks, StatePublishers):
    """Expose the current Rflyarm ROS 2 command and state contract.

    Arm positions remain radians; the public ``gripper.position`` command and
    feedback are normalized to [-1, 1], with conversion to physical radians
    at this boundary.

    ``/task/command`` action ``takeoff`` is the sole transition out of the
    initial fixed state. Flight pose/velocity commands require that transition;
    arm joint commands are also available while the platform is fixed.
    A supplied camera adds RGB-D and ``CameraInfo`` topics
    without changing the control contract.
    """

    def __init__(
        self,
        gripper_controller,
        arm_controller,
        flight_controller,
        depth_camera=None,
        request_takeoff=None,
        takeoff_enabled=None,
        publish_hz: float = DEFAULT_PUBLISH_CONFIG.state_hz,
        camera_publish_hz: float = DEFAULT_PUBLISH_CONFIG.camera_hz,
        camera_streams=None,
        ceiling_bulb=None,
        synchronized_state_queue_depth: int | None = None,
        camera_queue_depth: int | None = None,
        camera_reliability: ReliabilityPolicy | str | None = None,
    ) -> None:
        self.bind_controllers(
            gripper_controller, arm_controller, flight_controller,
            request_takeoff, takeoff_enabled, ceiling_bulb,
        )
        self.publish_period = 1.0 / validate_positive_rate(publish_hz, "publish_hz")
        self.camera_publish_hz = validate_positive_rate(camera_publish_hz, "camera_publish_hz")
        self.synchronized_state_queue_depth = (
            DEFAULT_PUBLISH_CONFIG.synchronized_state_queue_depth
            if synchronized_state_queue_depth is None
            else int(synchronized_state_queue_depth)
        )
        self.camera_queue_depth = (
            DEFAULT_PUBLISH_CONFIG.camera_queue_depth
            if camera_queue_depth is None
            else int(camera_queue_depth)
        )
        self.camera_reliability = (
            ReliabilityPolicy.BEST_EFFORT if camera_reliability is None else camera_reliability
        )
        if self.synchronized_state_queue_depth < 1:
            raise ValueError("synchronized_state_queue_depth must be positive")
        if self.camera_queue_depth < 1:
            raise ValueError("camera_queue_depth must be positive")
        self.publish_accumulator = 0.0
        self.last_sim_time_ns = -1

        self._owns_rclpy_context = not rclpy.ok()
        if self._owns_rclpy_context:
            # The scene loop owns termination. Keep the context alive until
            # the final state publication and native writer teardown finish.
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node(ROS_NODE_NAME)
        self.node.declare_parameter("velocity_control_mode", "auto")
        self.node.declare_parameter(
            "angular_max_tilt_deg", math.degrees(self.flight.max_rate_control_tilt)
        )
        self.node.declare_parameter(
            "angular_max_horizontal_speed", self.flight.max_rate_horizontal_speed
        )
        self.node.declare_parameter(
            "angular_max_horizontal_distance", self.flight.max_rate_horizontal_distance
        )
        self.node.add_on_set_parameters_callback(self._validate_velocity_parameters)
        # Keep motion targets fresh and allow bursts of discrete task actions.
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.state_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        command_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.command_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        task_command_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.task_command_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        velocity_command_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.velocity_command_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        # Synchronization is based on source stamps, independent of DDS history.
        sync_state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=self.synchronized_state_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        clock_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.clock_queue_depth,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.joint_state_publisher = self.node.create_publisher(
            JointState, TOPICS.joint_states, sync_state_qos
        )
        self.arm_joint_velocity_publisher = self.node.create_publisher(
            JointState, TOPICS.arm_joint_velocity, sync_state_qos
        )
        self.arm_ee_position_publisher = self.node.create_publisher(
            Float64MultiArray, TOPICS.arm_ee_position, qos
        )
        self.arm_ee_world_position_publisher = self.node.create_publisher(
            Float64MultiArray, TOPICS.arm_ee_world_position, qos
        )
        self.drone_pose_publisher = self.node.create_publisher(
            PoseStamped, TOPICS.drone_pose, sync_state_qos
        )
        self.drone_velocity_publisher = self.node.create_publisher(
            TwistStamped, TOPICS.drone_velocity, sync_state_qos
        )
        self.task_state_publisher = self.node.create_publisher(String, TOPICS.task_state, qos)
        self.clock_publisher = self.node.create_publisher(Clock, TOPICS.clock, clock_qos)
        self.depth_camera_publishers = []
        if camera_streams is not None:
            for stream in camera_streams:
                self.depth_camera_publishers.append(
                    DepthCameraRos2Publisher(
                        self.node,
                        stream["camera"],
                        publish_hz=self.camera_publish_hz,
                        topic_prefix=stream["topic_prefix"],
                        frame_id=stream["frame_id"],
                        queue_depth=self.camera_queue_depth,
                        reliability=self.camera_reliability,
                    )
                )
        elif depth_camera is not None:
            self.depth_camera_publishers.append(
                DepthCameraRos2Publisher(
                    self.node,
                    depth_camera,
                    publish_hz=self.camera_publish_hz,
                    queue_depth=self.camera_queue_depth,
                    reliability=self.camera_reliability,
                )
            )
        self.depth_camera_publisher = (
            self.depth_camera_publishers[0] if self.depth_camera_publishers else None
        )
        self.node.create_subscription(
            JointState,
            TOPICS.joint_command,
            self._joint_command_callback,
            command_qos,
        )
        self.node.create_subscription(
            Float64,
            TOPICS.gripper_command,
            self._gripper_command_callback,
            command_qos,
        )
        self.node.create_subscription(
            JointState,
            TOPICS.arm_command_joint_velocity,
            self._arm_joint_velocity_callback,
            velocity_command_qos,
        )
        self.node.create_subscription(
            Float64MultiArray,
            TOPICS.arm_command_ee_position,
            self._arm_ee_position_callback,
            command_qos,
        )
        self.node.create_subscription(
            PoseStamped,
            TOPICS.drone_command_pose,
            self._flight_command_callback,
            command_qos,
        )
        self.node.create_subscription(
            TwistStamped,
            TOPICS.drone_command_velocity,
            self._flight_velocity_callback,
            velocity_command_qos,
        )
        self.node.create_subscription(
            String,
            TOPICS.task_command,
            self._task_command_callback,
            task_command_qos,
        )
        camera_topics = ""
        if self.depth_camera_publishers:
            topic_names = []
            for publisher in self.depth_camera_publishers:
                topic_names.extend(
                    [
                        publisher.color_image_topic,
                        publisher.depth_image_topic,
                        publisher.color_camera_info_topic,
                        publisher.depth_camera_info_topic,
                    ]
                )
            camera_topics = ", " + ", ".join(topic_names)
        commandable = list(self.arm.joint_names) + [GRIPPER_COMMAND_NAME]
        self.node.get_logger().info(
            f"Rflyarm ROS ready: {TOPICS.joint_command} "
            f"name={commandable}, {TOPICS.gripper_command} (normalized [-1, +1]), "
            f"{TOPICS.arm_command_ee_position}, {TOPICS.arm_ee_position}, "
            f"{TOPICS.arm_ee_world_position}, "
            f"{TOPICS.arm_command_joint_velocity}, {TOPICS.arm_joint_velocity}, "
            f"{TOPICS.drone_command_pose}, "
            f"{TOPICS.drone_command_velocity}, "
            f"{TOPICS.drone_pose}, {TOPICS.joint_states}, "
            f"{TOPICS.drone_velocity}, "
            f"{TOPICS.task_command}, {TOPICS.task_state}{camera_topics}"
        )
        self.node.get_logger().info(
            "FK orientation calibration ready; asset/model pitch bias is removed "
            "before IK and EE feedback"
        )

    def bind_controllers(
        self, gripper_controller, arm_controller, flight_controller,
        request_takeoff, takeoff_enabled, ceiling_bulb,
    ):
        self.gripper = gripper_controller
        self.arm = arm_controller
        self.flight = flight_controller
        self.arm_motion = ArmCartesianMotion(self.arm)
        self.task_interface = TaskInterface(
            flight_controller=self.flight,
            request_takeoff=request_takeoff,
            takeoff_enabled=takeoff_enabled,
            ceiling_bulb=ceiling_bulb,
        )

    def process_commands(self) -> None:
        # Bound the work per physics step even during a burst of task actions.
        for _ in range(8):
            rclpy.spin_once(self.node, timeout_sec=0.0)

    def update_arm_trajectory(self, dt: float) -> None:
        """Advance a pending EE command before the low-level arm update."""

        try:
            self.arm_motion.update(dt)
        except Exception as exc:
            self.node.get_logger().error(f"Cancelled Cartesian EE trajectory: {exc}")
            self.arm_motion.cancel()

    def shutdown(self) -> None:
        self.node.get_logger().info(
            "FK/asset maximum observed error: position="
            f"{self.arm_motion.max_fk_body_position_error_m:.6f} m, "
            f"pitch={self.arm_motion.max_fk_body_pitch_error_rad:.6f} rad"
        )
        self.node.destroy_node()
        if self._owns_rclpy_context and rclpy.ok():
            rclpy.shutdown()


__all__ = ["RflyarmRos2Bridge"]
