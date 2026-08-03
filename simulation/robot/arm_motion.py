"""Cartesian motion coordination and FK/PhysX consistency diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from simulation.robot.arm_kinematics import EndEffectorPose, FlightArmKinematics
from simulation.robot.arm_trajectory import (
    CartesianQuinticTrajectory,
    DEFAULT_CARTESIAN_MAX_ANGULAR_ACCELERATION_RAD_S2,
    DEFAULT_CARTESIAN_MAX_ANGULAR_VELOCITY_RAD_S,
    DEFAULT_CARTESIAN_MAX_LINEAR_ACCELERATION_M_S2,
    DEFAULT_CARTESIAN_MAX_LINEAR_VELOCITY_M_S,
    cartesian_start_pose,
)


@dataclass(frozen=True, slots=True)
class ArmMotionPlan:
    """Summary of one accepted reduced Cartesian command."""

    target_joint_positions: tuple[float, ...]
    duration_s: float


@dataclass(frozen=True, slots=True)
class ArmMotionFeedback:
    """Measured TCP feedback and any one-shot alignment diagnostic."""

    pose: EndEffectorPose
    fk_position_error_m: float
    fk_pitch_error_rad: float
    diagnostic_message: str | None = None
    diagnostic_is_warning: bool = False


class ArmCartesianMotion:
    """Own Cartesian trajectories, continuous IK, and FK validation.

    The class deliberately has no ROS dependency.  It receives reduced TCP
    goals from the bridge, advances them once per physics step, and compares
    the URDF model against the independent PhysX link measurement used for
    public feedback.
    """

    def __init__(self, arm_controller) -> None:
        self.arm = arm_controller
        self.kinematics = FlightArmKinematics()
        self.trajectory = CartesianQuinticTrajectory(
            max_linear_velocity_m_s=DEFAULT_CARTESIAN_MAX_LINEAR_VELOCITY_M_S,
            max_linear_acceleration_m_s2=(
                DEFAULT_CARTESIAN_MAX_LINEAR_ACCELERATION_M_S2
            ),
            max_angular_velocity_rad_s=min(
                DEFAULT_CARTESIAN_MAX_ANGULAR_VELOCITY_RAD_S,
                0.75 * self.arm.max_speed_rad_s,
            ),
            max_angular_acceleration_rad_s2=(
                DEFAULT_CARTESIAN_MAX_ANGULAR_ACCELERATION_RAD_S2
            ),
        )
        self._trajectory_joint_seed = None
        self._last_target_position = None
        self.last_fk_body_position_error_m = 0.0
        self.max_fk_body_position_error_m = 0.0
        self.last_fk_body_pitch_error_rad = 0.0
        self.max_fk_body_pitch_error_rad = 0.0
        self._fk_alignment_checked = False
        self._fk_alignment_warning_emitted = False
        self._calibrate_fk_orientation()

    @staticmethod
    def pitch_from_quaternion(quaternion: torch.Tensor) -> float:
        """Return tool-axis pitch from one quaternion in xyzw order."""

        quaternion = quaternion.reshape(4)
        tool_axis = quaternion.new_tensor((0.0, 0.0, 1.0))
        vector_part = quaternion[:3]
        scalar_part = quaternion[3]
        cross = 2.0 * torch.cross(vector_part, tool_axis, dim=-1)
        rotated_axis = tool_axis + scalar_part * cross + torch.cross(
            vector_part, cross, dim=-1
        )
        return math.atan2(
            float(rotated_axis[2].item()),
            math.hypot(
                float(rotated_axis[0].item()),
                float(rotated_axis[1].item()),
            ),
        )

    def _calibrate_fk_orientation(self) -> None:
        """Calibrate the URDF link pitch against the live USD/PhysX frame."""

        measured_joints = self.arm.positions()[0].detach().cpu().numpy()
        _measured_position, measured_quaternion = (
            self.arm.measured_end_effector_pose()
        )
        raw_model_pitch = self.kinematics.forward(measured_joints).pitch
        asset_pitch = self.pitch_from_quaternion(
            measured_quaternion[0].detach().cpu()
        )
        # Only the reduced pitch coordinate is calibrated.  This five-DOF arm
        # cannot command an arbitrary full orientation.
        self.kinematics.set_pitch_offset(asset_pitch - raw_model_pitch)

    def measured_pose(self) -> EndEffectorPose:
        """Return the current reduced TCP pose from independent PhysX state."""

        measured_arm = self.arm.positions()[0].detach().cpu().numpy()
        measured_position, measured_quaternion = (
            self.arm.measured_end_effector_pose()
        )
        measured_position = measured_position[0].detach().cpu()
        measured_pitch = self.pitch_from_quaternion(
            measured_quaternion[0].detach().cpu()
        )
        return EndEffectorPose(
            x=float(measured_position[0].item()),
            y=float(measured_position[1].item()),
            z=float(measured_position[2].item()),
            pitch=measured_pitch,
            roll=float(measured_arm[4]),
        )

    def plan(self, target_pose: EndEffectorPose) -> ArmMotionPlan:
        """Validate and start a synchronized Cartesian trajectory."""

        measured_arm = self.arm.positions()[0].detach().cpu().numpy()
        measured_pose = self.measured_pose()
        target_arm = self.kinematics.solve(target_pose, measured_arm)
        start_values = cartesian_start_pose(
            measured_pose.as_message_data(),
            target_pose.as_message_data(),
            self._last_target_position,
        )
        duration = self.trajectory.start(
            start_values,
            target_pose.as_message_data(),
        )
        self._trajectory_joint_seed = measured_arm.copy()
        self._last_target_position = (
            target_pose.x,
            target_pose.y,
            target_pose.z,
        )
        return ArmMotionPlan(
            target_joint_positions=tuple(float(value) for value in target_arm),
            duration_s=duration,
        )

    def cancel(self) -> None:
        """Cancel Cartesian control after a direct arm joint command or error."""

        self.trajectory.cancel()
        self._trajectory_joint_seed = None
        self._last_target_position = None

    def update(self, dt: float) -> bool:
        """Advance a pending Cartesian command by one physics step."""

        pose_values = self.trajectory.update(dt)
        if pose_values is None:
            return False
        target_pose = EndEffectorPose(*pose_values)
        seed = self._trajectory_joint_seed
        if seed is None:
            seed = self.arm.positions()[0].detach().cpu().numpy()
        try:
            joint_target = self.kinematics.solve_continuous(target_pose, seed)
            self.arm.set_joint_target(joint_target)
            self._trajectory_joint_seed = joint_target
        except Exception:
            self.cancel()
            raise
        return True

    def sample_feedback(self, arm_positions) -> ArmMotionFeedback:
        """Measure the TCP and update FK/asset error diagnostics."""

        measured_ee, measured_quaternion = self.arm.measured_end_effector_pose()
        measured_ee = measured_ee[0].detach().cpu()
        measured_quaternion = measured_quaternion[0].detach().cpu()
        measured_pitch = self.pitch_from_quaternion(measured_quaternion)

        if not self._fk_alignment_checked:
            # Contacts and tendon constraints may settle after construction.
            # Recalibrate from one coherent first-published state sample.
            raw_pose = self.kinematics.forward_raw(arm_positions)
            self.kinematics.set_pitch_offset(measured_pitch - raw_pose.pitch)

        fk_pose = self.kinematics.forward(arm_positions)
        fk_position = measured_ee.new_tensor((fk_pose.x, fk_pose.y, fk_pose.z))
        position_error = float((measured_ee - fk_position).norm().item())
        pitch_error = abs(
            math.atan2(
                math.sin(fk_pose.pitch - measured_pitch),
                math.cos(fk_pose.pitch - measured_pitch),
            )
        )
        self.last_fk_body_position_error_m = position_error
        self.max_fk_body_position_error_m = max(
            self.max_fk_body_position_error_m,
            position_error,
        )
        self.last_fk_body_pitch_error_rad = pitch_error
        self.max_fk_body_pitch_error_rad = max(
            self.max_fk_body_pitch_error_rad,
            pitch_error,
        )

        diagnostic_message = None
        diagnostic_is_warning = False
        if not self._fk_alignment_checked:
            self._fk_alignment_checked = True
            diagnostic_message = (
                "FK/asset alignment error at startup: position="
                f"{position_error:.6f} m, pitch={pitch_error:.6f} rad"
            )
            diagnostic_is_warning = (
                position_error > 0.005 or pitch_error > 0.02
            )
        elif (
            not self._fk_alignment_warning_emitted
            and (position_error > 0.010 or pitch_error > 0.04)
        ):
            self._fk_alignment_warning_emitted = True
            diagnostic_message = (
                "FK/asset alignment exceeded runtime tolerance: position="
                f"{position_error:.6f} m, pitch={pitch_error:.6f} rad"
            )
            diagnostic_is_warning = True

        measured_pose = EndEffectorPose(
            x=float(measured_ee[0].item()),
            y=float(measured_ee[1].item()),
            z=float(measured_ee[2].item()),
            pitch=measured_pitch,
            roll=float(arm_positions[4]),
        )
        return ArmMotionFeedback(
            pose=measured_pose,
            fk_position_error_m=position_error,
            fk_pitch_error_rad=pitch_error,
            diagnostic_message=diagnostic_message,
            diagnostic_is_warning=diagnostic_is_warning,
        )


__all__ = [
    "ArmCartesianMotion",
    "ArmMotionFeedback",
    "ArmMotionPlan",
]
