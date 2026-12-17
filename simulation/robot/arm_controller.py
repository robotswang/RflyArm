"""Position and velocity control of the five actuated arm joints."""

from __future__ import annotations

import math

import torch

from simulation.robot.arm_velocity import ArmVelocityControl
from simulation.robot.spec import (
    ACTIVE_JOINT_NAMES,
    ARM_FOLLOWER_JOINT_NAMES,
    ARM_TCP_OFFSET_Z_M,
    DEFAULT_ACTIVE_JOINT_LIMITS_RAD,
)


# arm_joint4 is no longer driven: a fixed tendon ties it to arm_joint2 and
# arm_joint3, so it must stay out of the commanded set.
ARM_JOINT_NAMES = ACTIVE_JOINT_NAMES

# Command limits in radians, mirroring the physics limits authored in degrees on
# each joint prim.  arm_joint1 and arm_joint6 keep their full revolute range.
ARM_JOINT_LIMITS_RAD = dict(DEFAULT_ACTIVE_JOINT_LIMITS_RAD)


class FlightArmController(ArmVelocityControl):
    """Safely drive the five actuated arm joints in model joint coordinates.

    The ROS API intentionally exposes the articulation's joint names and
    measured coordinates directly.  It does not reuse the legacy Lula/URDF
    convention, whose joint names and frame signs belong to the old model.
    """

    def __init__(self, robot, max_speed_rad_s: float = 1.0):
        self.robot = robot
        self.device = robot.device
        joint_ids, joint_names = robot.find_joints(
            list(ARM_JOINT_NAMES), preserve_order=True
        )
        if tuple(joint_names) != ARM_JOINT_NAMES:
            raise RuntimeError(
                "Rflyarm arm joints do not match the expected order: "
                f"{joint_names}"
            )
        self.joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.int32)
        self.joint_names = tuple(joint_names)
        missing = set(ARM_JOINT_NAMES) - set(ARM_JOINT_LIMITS_RAD)
        if missing:
            raise RuntimeError(f"Missing command limits for arm joints: {sorted(missing)}")
        self.joint_limits = torch.tensor(
            [ARM_JOINT_LIMITS_RAD[name] for name in self.joint_names],
            device=self.device,
            dtype=torch.float32,
        )
        self.velocity_joint_limits = self.joint_limits.clone()
        # Velocity integration must also respect the actual PhysX limits;
        # a software command range can be wider than an authored joint drive.
        physical_limits = getattr(robot.data, "joint_pos_limits", None)
        if physical_limits is not None:
            physical_limits = self._to_torch(physical_limits)[0, self.joint_ids.long()]
            self.velocity_joint_limits[:, 0] = torch.maximum(self.velocity_joint_limits[:, 0],physical_limits[:, 0])
            self.velocity_joint_limits[:, 1] = torch.minimum(self.velocity_joint_limits[:, 1],physical_limits[:, 1])
            if not bool(torch.all(self.velocity_joint_limits[:, 0] < self.velocity_joint_limits[:, 1])):
                raise RuntimeError("Arm software and physical joint limits do not overlap")
        # Passive joints are resolved by the USD tendon and mimic constraints.
        # They are looked up only so the launcher can keep its per-step joint
        # hold away from them.
        follower_ids, follower_names = robot.find_joints(
            list(ARM_FOLLOWER_JOINT_NAMES), preserve_order=True
        )
        if tuple(follower_names) != ARM_FOLLOWER_JOINT_NAMES:
            raise RuntimeError(
                "Rflyarm arm follower joints do not match the expected order: "
                f"{follower_names}"
            )
        self.follower_joint_ids = torch.tensor(
            follower_ids, device=self.device, dtype=torch.int32
        )
        self.follower_joint_names = tuple(follower_names)
        base_ids, base_names = robot.find_bodies(["flight_base"], preserve_order=True)
        ee_ids, ee_names = robot.find_bodies(["arm_link6"], preserve_order=True)
        if base_names != ["flight_base"] or ee_names != ["arm_link6"]:
            raise RuntimeError(
                "Expected flight_base and arm_link6 bodies for FK validation, got "
                f"{base_names} and {ee_names}"
            )
        self.base_body_id = base_ids[0]
        self.end_effector_body_id = ee_ids[0]
        self.max_speed_rad_s = float(max_speed_rad_s)
        if not math.isfinite(self.max_speed_rad_s) or self.max_speed_rad_s <= 0.0:
            raise ValueError("max_speed_rad_s must be finite and positive")
        measured = self.positions()
        self.target = measured.clone()
        self.commanded = measured.clone()
        self.control_mode = "position"
        self.max_joint_velocity_rad_s = 0.2
        self.max_joint_acceleration_rad_s2 = 0.2
        self.velocity_command_timeout_s = 0.5
        self.velocity_limit_margin_rad = 0.002
        self.velocity_target = torch.zeros_like(measured)
        self.velocity_reference = torch.zeros_like(measured)
        self._velocity_received_at = None
        self._zero_velocity_active = False
        self._clear_velocity_feedforward = False

    def _to_torch(self, array) -> torch.Tensor:
        value = getattr(array, "torch", array)
        return (
            value.to(self.device)
            if torch.is_tensor(value)
            else torch.as_tensor(value, device=self.device)
        )

    def positions(self) -> torch.Tensor:
        return self._to_torch(self.robot.data.joint_pos)[:, self.joint_ids]

    @staticmethod
    def _quaternion_multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """Multiply batches of xyzw quaternions."""

        first_vector, first_scalar = first[:, :3], first[:, 3:4]
        second_vector, second_scalar = second[:, :3], second[:, 3:4]
        vector = (
            first_scalar * second_vector
            + second_scalar * first_vector
            + torch.cross(first_vector, second_vector, dim=-1)
        )
        scalar = first_scalar * second_scalar - (
            first_vector * second_vector
        ).sum(dim=-1, keepdim=True)
        return torch.cat((vector, scalar), dim=-1)

    def measured_end_effector_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the fixed gripper TCP pose in the flight-base frame.

        The TCP is a local +Z offset from ``arm_link6``.  Rotate the offset
        with the measured link orientation before adding it to the relative
        position; adding a constant base-frame vector would be wrong whenever
        the arm or the flight platform rotates.
        """

        body_pose = self._to_torch(self.robot.data.body_link_pose_w)
        base_position = body_pose[:, self.base_body_id, :3]
        base_quaternion = body_pose[:, self.base_body_id, 3:7]
        ee_position = body_pose[:, self.end_effector_body_id, :3]
        ee_quaternion = body_pose[:, self.end_effector_body_id, 3:7]
        displacement_world = ee_position - base_position

        # Isaac Lab stores quaternions as xyzw.  Applying the inverse base
        # rotation yields the physical FLU-frame displacement without a CPU
        # synchronization or a dependency on a second kinematics model.
        vector_part = base_quaternion[:, :3]
        scalar_part = base_quaternion[:, 3:4]
        cross = 2.0 * torch.cross(vector_part, displacement_world, dim=-1)
        relative_position = displacement_world - scalar_part * cross + torch.cross(
            vector_part, cross, dim=-1
        )
        inverse_base = torch.cat((-vector_part, scalar_part), dim=-1)
        relative_quaternion = self._quaternion_multiply(inverse_base, ee_quaternion)

        tcp_offset = relative_position.new_zeros(relative_position.shape)
        tcp_offset[:, 2] = ARM_TCP_OFFSET_Z_M
        link_vector = relative_quaternion[:, :3]
        link_scalar = relative_quaternion[:, 3:4]
        cross = 2.0 * torch.cross(link_vector, tcp_offset, dim=-1)
        tcp_offset_base = tcp_offset + link_scalar * cross + torch.cross(
            link_vector, cross, dim=-1
        )
        relative_position = relative_position + tcp_offset_base
        return relative_position, relative_quaternion

    def measured_end_effector_position(self) -> torch.Tensor:
        """Return the fixed gripper TCP position in the flight-base frame."""

        return self.measured_end_effector_pose()[0]

    def set_joint_target(self, target) -> None:
        value = torch.as_tensor(target, device=self.device, dtype=torch.float32)
        if value.numel() != len(self.joint_names):
            raise ValueError(
                f"Arm target must contain {len(self.joint_names)} positions for "
                f"{self.joint_names}"
            )
        value = value.reshape(1, len(self.joint_names))
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError("Arm target positions must be finite")
        lower = self.joint_limits[:, 0].unsqueeze(0)
        upper = self.joint_limits[:, 1].unsqueeze(0)
        # IK can land a few ulps beyond a URDF limit when the analytical
        # solution is exactly on the boundary.  Treat that tiny numerical
        # overshoot as the boundary itself, but still reject real violations.
        limit_tolerance = 1.0e-6
        outside = torch.nonzero(
            (value < lower - limit_tolerance)
            | (value > upper + limit_tolerance),
            as_tuple=False,
        )
        if outside.numel():
            index = int(outside[0, 1].item())
            name = self.joint_names[index]
            low, high = ARM_JOINT_LIMITS_RAD[name]
            raise ValueError(
                f"Target for {name} must lie in [{low:.5f}, {high:.5f}] rad, "
                f"got {float(value[0, index].item()):.5f}"
            )
        self.enter_position_mode()
        self.target[:] = torch.maximum(torch.minimum(value, upper), lower)

    def set_named_targets(self, names, positions) -> None:
        """Apply a partial ``JointState`` command in model joint coordinates."""

        if len(names) != len(positions):
            raise ValueError("Joint command name and position arrays must have equal length")
        if not names:
            return
        next_target = self.target.clone()
        seen_names = set()
        for name, position in zip(names, positions):
            if name in ARM_FOLLOWER_JOINT_NAMES:
                raise ValueError(
                    f"{name} is a passive joint resolved by its USD tendon/mimic "
                    "constraint and cannot be commanded"
                )
            if name not in self.joint_names:
                raise ValueError(f"Unknown Rflyarm arm joint: {name}")
            if name in seen_names:
                raise ValueError(f"Duplicate arm joint command: {name}")
            value = float(position)
            if not math.isfinite(value):
                raise ValueError(f"Target for {name} must be finite")
            low, high = ARM_JOINT_LIMITS_RAD[name]
            if value < low or value > high:
                raise ValueError(
                    f"Target for {name} must lie in [{low:.5f}, {high:.5f}] rad, "
                    f"got {value:.5f}"
                )
            next_target[:, self.joint_names.index(name)] = value
            seen_names.add(name)
        self.enter_position_mode()
        self.target[:] = next_target

    def update(self, dt: float) -> None:
        """Advance the active position/velocity mode for the next step."""

        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Arm update dt must be finite and positive")
        if self.control_mode != "position":
            self._update_velocity(dt)
            return
        if self._clear_velocity_feedforward:
            self.robot.set_joint_velocity_target_index(target=torch.zeros_like(self.velocity_reference),joint_ids=self.joint_ids)
            self._clear_velocity_feedforward = False
        max_delta = self.max_speed_rad_s * dt
        delta = torch.clamp(self.target - self.commanded, -max_delta, max_delta)
        self.commanded += delta
        self.robot.set_joint_position_target_index(
            target=self.commanded, joint_ids=self.joint_ids
        )

    def position_errors(self, target=None) -> torch.Tensor:
        desired = self.target if target is None else torch.as_tensor(
            target, device=self.device, dtype=torch.float32
        ).reshape(1, len(self.joint_names))
        return (self.positions() - desired)[0]

    def joint_state(self):
        """Return measured positions, velocities and efforts for ROS 2.

        Only the actuated joints are published.  Passive joints resolved by
        USD tendon/mimic constraints are omitted.
        """

        all_positions = self._to_torch(self.robot.data.joint_pos)
        all_velocities = self._to_torch(self.robot.data.joint_vel)
        try:
            all_efforts = self._to_torch(self.robot.data.applied_torque)
        except Exception:
            all_efforts = torch.zeros_like(all_positions)
        joint_ids = self.joint_ids.to(dtype=torch.long)
        return (
            list(self.joint_names),
            all_positions[0, joint_ids].detach().cpu().tolist(),
            all_velocities[0, joint_ids].detach().cpu().tolist(),
            all_efforts[0, joint_ids].detach().cpu().tolist(),
        )
