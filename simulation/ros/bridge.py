"""ROS 2 message bridge for flight, arm, gripper, task, clock and camera state."""

from __future__ import annotations

import json
import math

import numpy as np

from simulation.ros.bootstrap import ensure_isaac_ros_python_path


ensure_isaac_ros_python_path()

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from simulation.robot.arm_kinematics import EndEffectorPose
from simulation.robot.arm_motion import ArmCartesianMotion
from simulation.robot.spec import (
    gripper_angle_rad_to_normalized,
    gripper_normalized_to_angle_rad,
)
from simulation.ros.contract import (
    DEFAULT_PUBLISH_CONFIG,
    FRAMES,
    GRIPPER_COMMAND_NAME,
    ROS_NODE_NAME,
    TOPICS,
    validate_positive_rate,
)
from simulation.ros.depth_camera_publisher import DepthCameraRos2Publisher
from simulation.ros.task_interface import TaskInterface


class RflyarmRos2Bridge:
    """Expose the current Rflyarm ROS 2 command and state contract.

    Arm positions remain radians; the public ``gripper.position`` command and
    feedback are normalized to [-1, 1], with conversion to physical radians
    at this boundary.

    ``/task/command`` action ``takeoff`` is the sole transition out of the
    initial fixed state.  ``/drone/cmd_pose`` is accepted only after that
    transition.  A supplied camera adds RGB-D and ``CameraInfo`` topics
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
    ) -> None:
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
        self.publish_period = 1.0 / validate_positive_rate(
            publish_hz, "publish_hz"
        )
        self.camera_publish_hz = validate_positive_rate(
            camera_publish_hz, "camera_publish_hz"
        )
        self.publish_accumulator = 0.0
        self.last_sim_time_ns = -1

        self._owns_rclpy_context = not rclpy.ok()
        if self._owns_rclpy_context:
            rclpy.init(args=None)
        self.node = rclpy.create_node(ROS_NODE_NAME)
        # Keep the two directions on separate profiles: outbound state is
        # latest-value-wins, inbound commands must not be dropped.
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
        # ``/joint_states`` and ``/drone/pose`` are consumed by exact-timestamp
        # synchronizers, so they must not overwrite an unacknowledged sample.
        sync_state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=DEFAULT_PUBLISH_CONFIG.synchronized_state_queue_depth,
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
        self.task_state_publisher = self.node.create_publisher(
            String, TOPICS.task_state, qos
        )
        self.clock_publisher = self.node.create_publisher(
            Clock, TOPICS.clock, clock_qos
        )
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
                    )
                )
        elif depth_camera is not None:
            self.depth_camera_publishers.append(
                DepthCameraRos2Publisher(
                    self.node,
                    depth_camera,
                    publish_hz=self.camera_publish_hz,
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
            String,
            TOPICS.task_command,
            self._task_command_callback,
            command_qos,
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
            f"name={commandable} (gripper.position normalized [-1, +1]), "
            f"{TOPICS.arm_command_ee_position}, {TOPICS.arm_ee_position}, "
            f"{TOPICS.arm_ee_world_position}, "
            f"{TOPICS.drone_command_pose}, "
            f"{TOPICS.drone_pose}, {TOPICS.joint_states}, "
            f"{TOPICS.drone_velocity}, "
            f"{TOPICS.task_command}, {TOPICS.task_state}{camera_topics}"
        )
        self.node.get_logger().info(
            "FK orientation calibration ready; asset/model pitch bias is removed "
            "before IK and EE feedback"
        )

    @staticmethod
    def _stamp(sim_time_ns: int) -> Time:
        stamp = Time()
        stamp.sec = int(sim_time_ns // 1_000_000_000)
        stamp.nanosec = int(sim_time_ns % 1_000_000_000)
        return stamp

    def _joint_command_callback(self, message: JointState) -> None:
        """Accept arm-radian targets and a normalized gripper position."""

        try:
            if len(message.name) != len(message.position):
                raise ValueError(
                    "Joint command name and position arrays must have equal length"
                )
            arm_names = []
            arm_positions = []
            gripper_names = []
            gripper_positions = []
            seen_names = set()
            for name, position in zip(message.name, message.position):
                if name in seen_names:
                    raise ValueError(f"Duplicate joint command: {name}")
                seen_names.add(name)
                numeric_position = float(position)
                if not math.isfinite(numeric_position):
                    raise ValueError(f"Target for {name} must be finite")
                if name in self.arm.joint_names:
                    arm_names.append(name)
                    arm_positions.append(numeric_position)
                elif name == GRIPPER_COMMAND_NAME:
                    # The public JointState command is normalized.  The
                    # controller itself remains in physical radians.
                    angle_rad = gripper_normalized_to_angle_rad(numeric_position)
                    gripper_names.append(name)
                    gripper_positions.append(angle_rad)
                else:
                    raise ValueError(
                        f"Unknown joint '{name}'; expected one of "
                        f"{self.arm.joint_names} or '{GRIPPER_COMMAND_NAME}'"
                    )
            # Validate the complete message before changing either controller.
            # A single JointState can still update arm and gripper together.
            self.arm.set_named_targets(arm_names, arm_positions)
            self.gripper.set_named_targets(gripper_names, gripper_positions)
            # Gripper commands are independent of the arm Cartesian path.  A
            # gripper-only message must neither cancel the EE trajectory nor
            # erase the repeated-position history used by the next attitude
            # stroke.
            if arm_names:
                self.arm_motion.cancel()
        except Exception as exc:
            self.node.get_logger().error(f"Rejected joint command: {exc}")

    def _arm_ee_position_callback(self, message: Float64MultiArray) -> None:
        """Plan a reduced Cartesian command from a consistent five-value array.

        Contract: ``[x_m, y_m, z_m, pitch_rad, roll_rad]``.
        Position is relative to ``flight_base`` in FLU coordinates.  The
        end-effector point is a fixed TCP on the local +Z axis of
        ``arm_link6``.  The gripper remains a separate normalized
        ``/joint_command`` field; its internal master-joint target is radians.
        """

        try:
            if len(message.data) != 5:
                raise ValueError(
                    f"{TOPICS.arm_command_ee_position} requires "
                    "[x, y, z, pitch, roll]"
                )
            values = [float(value) for value in message.data]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("End-effector command values must be finite")
            x, y, z, pitch, roll = values
            target_pose = EndEffectorPose(x=x, y=y, z=z, pitch=pitch, roll=roll)
            plan = self.arm_motion.plan(target_pose)
            self.node.get_logger().info(
                "Accepted Cartesian EE command: position=(%.4f, %.4f, %.4f) m, "
                "pitch=%.4f rad, roll=%.4f rad, joints=%s, duration=%.3f s"
                % (
                    x,
                    y,
                    z,
                    pitch,
                    roll,
                    ",".join(
                        f"{value:.4f}" for value in plan.target_joint_positions
                    ),
                    plan.duration_s,
                )
            )
        except Exception as exc:
            self.node.get_logger().error(
                f"Rejected {TOPICS.arm_command_ee_position} command: {exc}"
            )

    @staticmethod
    def _rotation_matrix_from_quaternion(quaternion: np.ndarray) -> np.ndarray:
        x, y, z, w = (float(value) for value in quaternion)
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if not math.isfinite(norm) or norm < 1.0e-8:
            raise ValueError("platform orientation quaternion is invalid")
        x, y, z, w = (value / norm for value in (x, y, z, w))
        return np.asarray(
            (
                (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
                (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
                (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
            ),
            dtype=float,
        )

    @staticmethod
    def _tool_axis_from_reduced_pose(
        pose: EndEffectorPose, base_to_tcp: np.ndarray
    ) -> np.ndarray:
        horizontal = np.asarray(base_to_tcp[:2], dtype=float)
        norm = float(np.linalg.norm(horizontal))
        if norm < 1.0e-8:
            horizontal = np.asarray((0.0, 1.0), dtype=float)
        else:
            horizontal = horizontal / norm
        axis = np.asarray(
            (
                math.cos(pose.pitch) * horizontal[0],
                math.cos(pose.pitch) * horizontal[1],
                math.sin(pose.pitch),
            ),
            dtype=float,
        )
        axis_norm = float(np.linalg.norm(axis))
        return axis / max(axis_norm, 1.0e-12)

    def _body_to_world_ee_pose(
        self,
        body_pose: EndEffectorPose,
        base_position: np.ndarray,
        quaternion: np.ndarray,
    ) -> EndEffectorPose:
        rotation = self._rotation_matrix_from_quaternion(quaternion)
        base_to_tcp_body = body_pose.position
        tcp_world = base_position + rotation @ base_to_tcp_body
        axis_body = self._tool_axis_from_reduced_pose(body_pose, base_to_tcp_body)
        axis_world = rotation @ axis_body
        world_pitch = math.atan2(
            float(axis_world[2]),
            math.hypot(float(axis_world[0]), float(axis_world[1])),
        )
        return EndEffectorPose(
            x=float(tcp_world[0]),
            y=float(tcp_world[1]),
            z=float(tcp_world[2]),
            pitch=world_pitch,
            roll=body_pose.roll,
        )

    @staticmethod
    def _yaw_from_quaternion(orientation) -> float:
        values = tuple(
            float(value)
            for value in (
                orientation.x,
                orientation.y,
                orientation.z,
                orientation.w,
            )
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{TOPICS.drone_command_pose} orientation must be finite")
        x, y, z, w = values
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if not math.isfinite(norm):
            raise ValueError(
                f"{TOPICS.drone_command_pose} orientation norm must be finite"
            )
        if norm < 1.0e-8:
            raise ValueError(
                f"{TOPICS.drone_command_pose} orientation quaternion is zero"
            )
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
        yaw = math.atan2(
            2.0 * (w * z + x * y),
            1.0 - 2.0 * (y * y + z * z),
        )
        if not math.isfinite(yaw):
            raise ValueError(f"{TOPICS.drone_command_pose} yaw must be finite")
        return yaw

    def _flight_command_callback(self, message: PoseStamped) -> None:
        """Update the controller target after an explicit takeoff only."""

        try:
            if not self.task_interface.is_takeoff_enabled():
                raise RuntimeError(
                    f"send {{\"action\":\"takeoff\"}} on "
                    f"{TOPICS.task_command} before {TOPICS.drone_command_pose}"
                )
            if message.header.frame_id not in ("", FRAMES.map):
                raise ValueError(
                    f"{TOPICS.drone_command_pose} frame_id must be '{FRAMES.map}'"
                )
            position = tuple(
                float(value)
                for value in (
                    message.pose.position.x,
                    message.pose.position.y,
                    message.pose.position.z,
                )
            )
            if not all(math.isfinite(value) for value in position):
                raise ValueError(f"{TOPICS.drone_command_pose} position must be finite")
            yaw = self._yaw_from_quaternion(message.pose.orientation)
            self.flight.set_target(position, yaw=yaw)
            self.node.get_logger().info(
                "Flight target accepted: position=(%.3f, %.3f, %.3f), yaw=%.3f"
                % (*position, yaw)
            )
        except Exception as exc:
            self.node.get_logger().error(f"Rejected flight command: {exc}")

    def _task_command_callback(self, message: String) -> None:
        """Queue a validated task command without touching simulation state."""

        try:
            self.task_interface.enqueue(message.data)
        except Exception as exc:
            self.node.get_logger().error(f"Rejected {TOPICS.task_command}: {exc}")

    def process_task_commands(self) -> int:
        """Apply queued task commands from the simulator/physics thread.

        ROS callbacks only enqueue data.  The runtime calls this method once
        per physics step immediately after ``rclpy.spin_once``.
        """

        processed, failures = self.task_interface.process_pending()
        for failure in failures:
            self.node.get_logger().error(
                f"Failed to execute {TOPICS.task_command} command "
                f"{failure.command!r}: {failure.error}"
            )
        return processed

    def _publish_task_state(self) -> None:
        # Keep ``state_payload`` insertion order (takeoff_enabled,
        # platform_locked, bulb_state, progress_deg) rather than sorting the
        # keys: the payload reads top-down from platform readiness to bulb
        # progress, which alphabetical order would scramble.  Consumers decode
        # by key, so field order is presentation only.
        message = String()
        message.data = json.dumps(
            self.task_interface.state_payload(),
            allow_nan=False,
            separators=(",", ":"),
        )
        self.task_state_publisher.publish(message)

    def process_commands(self) -> None:
        rclpy.spin_once(self.node, timeout_sec=0.0)

    def update_arm_trajectory(self, dt: float) -> None:
        """Advance a pending EE command before the low-level arm update."""

        try:
            self.arm_motion.update(dt)
        except Exception as exc:
            self.node.get_logger().error(f"Cancelled Cartesian EE trajectory: {exc}")
            self.arm_motion.cancel()

    def publish_states(self, sim_time_ns: int, dt: float) -> None:
        sim_time_ns = int(sim_time_ns)
        if sim_time_ns < self.last_sim_time_ns:
            raise ValueError(
                f"Simulation time moved backwards: {sim_time_ns} < {self.last_sim_time_ns}"
            )
        self.last_sim_time_ns = sim_time_ns
        elapsed = max(float(dt), 0.0)
        stamp = self._stamp(sim_time_ns)
        # /clock is a tiny CPU-only message.  Publishing it every physics step
        # keeps simulation-time consumers ahead of state and camera samples;
        # it does not read any GPU tensor.
        clock = Clock()
        clock.clock = stamp
        self.clock_publisher.publish(clock)

        self.publish_accumulator += elapsed
        if self.publish_accumulator < self.publish_period:
            for camera_publisher in self.depth_camera_publishers:
                camera_publisher.update(sim_time_ns, elapsed)
            return
        self.publish_accumulator %= self.publish_period
        position, quaternion, linear_velocity_w, angular_velocity_b = self.flight.state()
        pose_message = PoseStamped()
        pose_message.header.stamp = stamp
        pose_message.header.frame_id = FRAMES.map
        (
            pose_message.pose.position.x,
            pose_message.pose.position.y,
            pose_message.pose.position.z,
        ) = (float(value) for value in position[0].tolist())
        (
            pose_message.pose.orientation.x,
            pose_message.pose.orientation.y,
            pose_message.pose.orientation.z,
            pose_message.pose.orientation.w,
        ) = (float(value) for value in quaternion[0].tolist())
        self.drone_pose_publisher.publish(pose_message)

        # Publish the simulator's measured platform velocity with the exact
        # same stamp as pose and joint feedback.  The flight controller exposes
        # world-frame linear velocity and body-frame angular velocity; keeping
        # those conventions explicit avoids estimating velocity by noisy ROS
        # message differencing in the IL recorder.
        velocity_message = TwistStamped()
        velocity_message.header.stamp = stamp
        velocity_message.header.frame_id = FRAMES.flight_base
        (
            velocity_message.twist.linear.x,
            velocity_message.twist.linear.y,
            velocity_message.twist.linear.z,
        ) = (float(value) for value in linear_velocity_w[0].tolist())
        (
            velocity_message.twist.angular.x,
            velocity_message.twist.angular.y,
            velocity_message.twist.angular.z,
        ) = (float(value) for value in angular_velocity_b[0].tolist())
        self.drone_velocity_publisher.publish(velocity_message)

        arm_names, arm_positions, arm_velocities, arm_efforts = self.arm.joint_state()
        gripper_names, gripper_positions, gripper_velocities, gripper_efforts = (
            self.gripper.joint_state()
        )
        # Keep the simulator/controller in radians, but expose the gripper
        # position through the public normalized [-1, 1] ROS contract.
        gripper_positions = [
            gripper_angle_rad_to_normalized(position)
            for position in gripper_positions
        ]
        message = JointState()
        message.header.stamp = stamp
        message.name = arm_names + gripper_names
        message.position = arm_positions + gripper_positions
        message.velocity = arm_velocities + gripper_velocities
        message.effort = arm_efforts + gripper_efforts
        self.joint_state_publisher.publish(message)

        # Feedback is always the independent PhysX TCP measurement.  The
        # motion layer separately cross-checks it against model FK.
        feedback = self.arm_motion.sample_feedback(arm_positions)
        if feedback.diagnostic_message is not None:
            logger = self.node.get_logger()
            if feedback.diagnostic_is_warning:
                logger.warning(feedback.diagnostic_message)
            else:
                logger.info(feedback.diagnostic_message)
        ee_message = Float64MultiArray()
        ee_message.data = feedback.pose.as_message_data()
        self.arm_ee_position_publisher.publish(ee_message)
        world_ee_message = Float64MultiArray()
        world_feedback = self._body_to_world_ee_pose(
            feedback.pose,
            np.asarray(position[0].detach().cpu().tolist(), dtype=float),
            np.asarray(quaternion[0].detach().cpu().tolist(), dtype=float),
        )
        world_ee_message.data = world_feedback.as_message_data()
        self.arm_ee_world_position_publisher.publish(world_ee_message)
        self._publish_task_state()
        # Publish the camera after /clock so simulation-time consumers have
        # already observed this physical step.
        for camera_publisher in self.depth_camera_publishers:
            camera_publisher.update(sim_time_ns, elapsed)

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
