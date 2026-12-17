"""ROS command adapters. Only task actions defer execution to process_pending."""

from __future__ import annotations

import math

from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

from simulation.robot.arm_kinematics import EndEffectorPose
from simulation.robot.spec import gripper_normalized_to_angle_rad
from simulation.ros.contract import FRAMES, GRIPPER_COMMAND_NAME, TOPICS


class CommandCallbacks:
    """Callbacks bound to the bridge's controllers by the ROS executor."""

    def _gripper_command_callback(self, message: Float64) -> None:
        """Update only the gripper, leaving arm position and trajectory intact."""
        try:
            angle = gripper_normalized_to_angle_rad(message.data)
            self.gripper.set_named_targets([GRIPPER_COMMAND_NAME], [angle])
        except Exception as exc:
            self.node.get_logger().error(f"Rejected {TOPICS.gripper_command} command: {exc}")

    def _joint_command_callback(self, message: JointState) -> None:
        """Accept arm-radian targets and a normalized gripper position."""

        try:
            if len(message.name) != len(message.position):
                raise ValueError("Joint command name and position arrays must have equal length")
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

    def _arm_joint_velocity_callback(self, message: JointState) -> None:
        try:
            if message.position or message.effort:
                raise ValueError(
                    "Joint velocity command uses only name and velocity; position/effort must be empty"
                )
            self.arm.set_named_velocity_targets(message.name, message.velocity)
            self.arm_motion.cancel()
        except Exception as exc:
            self.node.get_logger().error(f"Rejected {TOPICS.arm_command_joint_velocity}: {exc}")

    def _arm_ee_position_callback(self, message: Float64MultiArray) -> None:
        """Plan a reduced Cartesian command from a consistent five-value array.

        Contract: ``[x_m, y_m, z_m, pitch_rad, roll_rad]``.
        Position is relative to ``flight_base`` in FLU coordinates.  The
        end-effector point is a fixed TCP on the local +Z axis of
        ``arm_link6``.  Independent gripper updates use ``/gripper/cmd_position``.
        """

        try:
            if len(message.data) != 5:
                raise ValueError(f"{TOPICS.arm_command_ee_position} requires [x, y, z, pitch, roll]")
            values = [float(value) for value in message.data]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("End-effector command values must be finite")
            x, y, z, pitch, roll = values
            target_pose = EndEffectorPose(x=x, y=y, z=z, pitch=pitch, roll=roll)
            plan = self.arm_motion.plan(target_pose)
            self.arm.enter_position_mode()
            self.node.get_logger().info(
                "Accepted Cartesian EE command: position=(%.4f, %.4f, %.4f) m, "
                "pitch=%.4f rad, roll=%.4f rad, joints=%s, duration=%.3f s"
                % (
                    x,
                    y,
                    z,
                    pitch,
                    roll,
                    ",".join(f"{value:.4f}" for value in plan.target_joint_positions),
                    plan.duration_s,
                )
            )
        except Exception as exc:
            self.node.get_logger().error(f"Rejected {TOPICS.arm_command_ee_position} command: {exc}")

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
            raise ValueError(f"{TOPICS.drone_command_pose} orientation norm must be finite")
        if norm < 1.0e-8:
            raise ValueError(f"{TOPICS.drone_command_pose} orientation quaternion is zero")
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
                    f'send {{"action":"takeoff"}} on '
                    f"{TOPICS.task_command} before {TOPICS.drone_command_pose}"
                )
            if message.header.frame_id not in ("", FRAMES.map):
                raise ValueError(f"{TOPICS.drone_command_pose} frame_id must be '{FRAMES.map}'")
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
                "Flight target accepted: position=(%.3f, %.3f, %.3f), yaw=%.3f" % (*position, yaw)
            )
        except Exception as exc:
            self.node.get_logger().error(f"Rejected flight command: {exc}")

    @staticmethod
    def _validate_velocity_parameters(parameters):
        for parameter in parameters:
            if parameter.name == "velocity_control_mode" and parameter.value not in (
                "auto",
                "linear",
                "angular",
            ):
                return SetParametersResult(
                    successful=False, reason="velocity_control_mode must be auto, linear or angular"
                )
            if parameter.name in (
                "angular_max_tilt_deg",
                "angular_max_horizontal_speed",
                "angular_max_horizontal_distance",
            ):
                value = parameter.value
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    return SetParametersResult(
                        successful=False, reason=f"{parameter.name} must be positive and finite"
                    )
                if parameter.name == "angular_max_tilt_deg" and value > 45.0:
                    return SetParametersResult(
                        successful=False, reason="angular_max_tilt_deg must not exceed 45"
                    )
        return SetParametersResult(successful=True)

    def _flight_velocity_callback(self, message: TwistStamped) -> None:
        """Accept six map-frame velocity references with explicit priorities."""
        try:
            if not self.task_interface.is_takeoff_enabled():
                raise RuntimeError(
                    f'send {{"action":"takeoff"}} on {TOPICS.task_command} '
                    f"before {TOPICS.drone_command_velocity}"
                )
            if message.header.frame_id != FRAMES.map:
                raise ValueError(f"{TOPICS.drone_command_velocity} frame_id must be '{FRAMES.map}'")
            linear, angular = message.twist.linear, message.twist.angular
            values = tuple(
                float(value) for value in (linear.x, linear.y, linear.z, angular.x, angular.y, angular.z)
            )
            if not all(math.isfinite(value) for value in values):
                raise ValueError("velocity command values must be finite")
            mode = self.node.get_parameter("velocity_control_mode").value
            self.flight.max_rate_control_tilt = math.radians(
                self.node.get_parameter("angular_max_tilt_deg").value
            )
            self.flight.max_rate_horizontal_speed = self.node.get_parameter(
                "angular_max_horizontal_speed"
            ).value
            self.flight.max_rate_horizontal_distance = self.node.get_parameter(
                "angular_max_horizontal_distance"
            ).value
            previous_mode = (self.flight.control_mode, self.flight.velocity_control_mode)
            self.flight.set_velocity_target(values[:3], angular_velocity=values[3:], mode=mode)
            if (self.flight.control_mode, self.flight.velocity_control_mode) != previous_mode:
                self.node.get_logger().info(
                    f"Flight control mode: {self.flight.control_mode}/{self.flight.velocity_control_mode}; "
                    f"velocity watchdog={self.flight.velocity_command_timeout_s:.2f}s"
                )
                if self.flight.velocity_control_mode == "angular":
                    self.node.get_logger().info(
                        "Angular priority: track world angular.xyz and linear.z; "
                        "linear.x/y are references only, horizontal motion is tilt-coupled"
                    )
        except Exception as exc:
            self.node.get_logger().error(f"Rejected {TOPICS.drone_command_velocity}: {exc}")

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
                f"Failed to execute {TOPICS.task_command} command {failure.command!r}: {failure.error}"
            )
        return processed
