"""Timestamped ROS feedback from one physical sample per publication period."""

from __future__ import annotations

import json
import math

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TwistStamped
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from rflyarm.core.transforms import rotation_matrix_from_quaternion
from simulation.robot.arm_kinematics import EndEffectorPose
from simulation.robot.spec import gripper_angle_rad_to_normalized
from simulation.ros.contract import FRAMES


class StatePublishers:
    """Publish telemetry on the bridge's own node and configured endpoints."""

    _rotation_matrix_from_quaternion = staticmethod(rotation_matrix_from_quaternion)

    @staticmethod
    def _stamp(sim_time_ns: int) -> Time:
        stamp = Time()
        stamp.sec = int(sim_time_ns // 1_000_000_000)
        stamp.nanosec = int(sim_time_ns % 1_000_000_000)
        return stamp

    @staticmethod
    def _tool_axis_from_reduced_pose(pose: EndEffectorPose, base_to_tcp: np.ndarray) -> np.ndarray:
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

    def _publish_task_state(self) -> None:
        # Keep ``state_payload`` insertion order (takeoff_enabled,
        # platform_locked, bulb_state, progress_deg) rather than sorting the
        # keys: the payload reads top-down from platform readiness to bulb
        # progress, which alphabetical order would scramble.  Consumers decode
        # by key, so field order is presentation only.
        message = String()
        payload = self.task_interface.state_payload()
        payload.update(
            {
                "flight_control_mode": self.flight.control_mode,
                "velocity_control_mode": self.flight.velocity_control_mode,
                "angular_limit_latched": self.flight.angular_limit_latched,
                "angular_limit_reason": self.flight.angular_recovery_reason,
            }
        )
        message.data = json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
        )
        self.task_state_publisher.publish(message)

    def publish_states(self, sim_time_ns: int, dt: float, *, force=False) -> bool:
        sim_time_ns = int(sim_time_ns)
        if sim_time_ns < self.last_sim_time_ns:
            raise ValueError(f"Simulation time moved backwards: {sim_time_ns} < {self.last_sim_time_ns}")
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
        state_publish_due = force or self.publish_accumulator >= self.publish_period
        if state_publish_due:
            self.publish_accumulator %= self.publish_period
            position, quaternion, linear_velocity_w, angular_velocity_b = self.flight.state()
            # Each CUDA-to-host read synchronizes the device. Reuse the
            # pose sample across pose, velocity and world TCP feedback.
            position_xyz = position[0].tolist()
            orientation_xyzw = quaternion[0].tolist()
            pose_message = PoseStamped()
            pose_message.header.stamp = stamp
            pose_message.header.frame_id = FRAMES.map
            (
                pose_message.pose.position.x,
                pose_message.pose.position.y,
                pose_message.pose.position.z,
            ) = (float(value) for value in position_xyz)
            (
                pose_message.pose.orientation.x,
                pose_message.pose.orientation.y,
                pose_message.pose.orientation.z,
                pose_message.pose.orientation.w,
            ) = (float(value) for value in orientation_xyzw)
            self.drone_pose_publisher.publish(pose_message)

            # Publish the simulator's measured platform velocity with the exact
            # same stamp as pose and joint feedback. Both ROS vectors are map-frame;
            # convert the controller's body angular velocity at this boundary.
            velocity_message = TwistStamped()
            velocity_message.header.stamp = stamp
            velocity_message.header.frame_id = FRAMES.map
            (
                velocity_message.twist.linear.x,
                velocity_message.twist.linear.y,
                velocity_message.twist.linear.z,
            ) = (float(value) for value in linear_velocity_w[0].tolist())
            angular_velocity_w = self._rotation_matrix_from_quaternion(
                np.asarray(orientation_xyzw, dtype=float)
            ) @ np.asarray(angular_velocity_b[0].tolist(), dtype=float)
            (
                velocity_message.twist.angular.x,
                velocity_message.twist.angular.y,
                velocity_message.twist.angular.z,
            ) = (float(value) for value in angular_velocity_w)
            self.drone_velocity_publisher.publish(velocity_message)

            arm_names, arm_positions, arm_velocities, arm_efforts = self.arm.joint_state()
            gripper_names, gripper_positions, gripper_velocities, gripper_efforts = (
                self.gripper.joint_state()
            )
            # Keep the simulator/controller in radians, but expose the gripper
            # position through the public normalized [-1, 1] ROS contract.
            gripper_positions = [
                gripper_angle_rad_to_normalized(position) for position in gripper_positions
            ]
            message = JointState()
            message.header.stamp = stamp
            message.name = arm_names + gripper_names
            message.position = arm_positions + gripper_positions
            message.velocity = arm_velocities + gripper_velocities
            message.effort = arm_efforts + gripper_efforts
            self.joint_state_publisher.publish(message)
            arm_velocity_message = JointState()
            arm_velocity_message.header.stamp = stamp
            arm_velocity_message.name = arm_names
            arm_velocity_message.velocity = arm_velocities
            self.arm_joint_velocity_publisher.publish(arm_velocity_message)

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
                np.asarray(position_xyz, dtype=float),
                np.asarray(orientation_xyzw, dtype=float),
            )
            world_ee_message.data = world_feedback.as_message_data()
            self.arm_ee_world_position_publisher.publish(world_ee_message)
            self._publish_task_state()
        # Publish the camera after /clock so simulation-time consumers have
        # already observed this physical step.
        for camera_publisher in self.depth_camera_publishers:
            camera_publisher.update(sim_time_ns, elapsed)
        return state_publish_due
