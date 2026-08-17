"""Controller for the six joints of the Rflyarm gripper."""

from __future__ import annotations

import math

import torch

from simulation.robot.spec import (
    GRIPPER_JOINT_NAMES,
    GRIPPER_MAX_ANGLE_RAD,
    GRIPPER_MIN_ANGLE_RAD,
    GRIPPER_POSITION_SIGNS,
    GRIPPER_TARGET_SLEW_RAD_S,
    PUBLIC_GRIPPER_NAME,
)


class FlightGripperController:
    """Drive the original one-master, five-mimic gripper topology."""

    def __init__(self, robot):
        self.robot = robot
        self.device = robot.device
        joint_ids, joint_names = robot.find_joints(
            list(GRIPPER_JOINT_NAMES), preserve_order=True
        )
        if tuple(joint_names) != GRIPPER_JOINT_NAMES:
            raise RuntimeError(
                "Rflyarm gripper joints do not match the expected order: "
                f"{joint_names}"
            )
        self.joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.int32)
        self.joint_names = tuple(joint_names)
        self.master_joint_id = self.joint_ids[0:1]
        self.master_joint_name = self.joint_names[0]
        self.position_signs = torch.tensor(
            GRIPPER_POSITION_SIGNS, device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        # The scene config has already authored the gripper's initial joint
        # coordinates (r1=+pi/6 rad and the five signed mimic coordinates).
        # Take that measured state as the controller's initial target instead
        # of injecting a command when the first simulation iteration runs.
        # This keeps the first published physical state at the scene-defined
        # open angle without a first-frame target jump.
        self.target = self.master_direction_positions().clone()
        self.command = self.target[:, 0].clone()
        # A ROS command sets ``goal``; ``target`` ramps toward it at a bounded
        # rate in :meth:`update`.  Without this the drive target jumps the full
        # 1.047 rad span in one physics step (~28-52 rad/s), which slams the
        # jaws into the payload: the contact rings by ~0.48 rad and the
        # reaction impulse perturbs the fixed platform.
        self.goal = float(self.target[0, 0].item())
        self.slew_rate_rad_s = GRIPPER_TARGET_SLEW_RAD_S

    @staticmethod
    def _validated_angle(angle_rad: float) -> float:
        value = float(angle_rad)
        if not math.isfinite(value):
            raise ValueError("Gripper angle must be finite")
        if not GRIPPER_MIN_ANGLE_RAD <= value <= GRIPPER_MAX_ANGLE_RAD:
            raise ValueError(
                "Gripper angle must be in "
                f"[{GRIPPER_MIN_ANGLE_RAD:.6f}, {GRIPPER_MAX_ANGLE_RAD:.6f}] rad, "
                f"got {value:.6f}"
            )
        return value

    def _to_torch(self, array) -> torch.Tensor:
        value = getattr(array, "torch", array)
        return (
            value.to(self.device)
            if torch.is_tensor(value)
            else torch.as_tensor(value, device=self.device)
        )

    def _positions(self) -> torch.Tensor:
        return self._to_torch(self.robot.data.joint_pos)[:, self.joint_ids]

    def positions(self) -> torch.Tensor:
        """Return measured joint angles in :data:`GRIPPER_JOINT_NAMES` order."""

        return self._positions()

    def master_direction_positions(self) -> torch.Tensor:
        """Return follower positions expressed in the master-joint direction."""

        return self._positions() * self.position_signs

    def set_angle(self, angle_rad: float) -> float:
        """Accept a physical master-joint angle in radians.

        The value is recorded as the goal; :meth:`update` walks the drive
        target toward it so the jaws close at a bounded speed.
        """

        angle_rad = self._validated_angle(angle_rad)
        self.command = torch.full(
            (self.robot.num_instances,),
            angle_rad,
            device=self.device,
            dtype=torch.float32,
        )
        self.goal = angle_rad
        self._write_target()
        return angle_rad

    def _write_target(self) -> None:
        self.robot.set_joint_position_target_index(
            target=self.target[:, :1],
            joint_ids=self.master_joint_id,
        )

    def update(self, dt: float) -> None:
        """Advance the drive target toward the goal at the slew limit."""

        step = float(dt) * self.slew_rate_rad_s
        if not math.isfinite(step) or step <= 0.0:
            return
        current = float(self.target[0, 0].item())
        remaining = self.goal - current
        if abs(remaining) <= step:
            if remaining == 0.0:
                return
            self.target[:] = self.goal
        else:
            self.target[:] = current + math.copysign(step, remaining)
        self._write_target()

    def set_named_targets(self, names, positions) -> None:
        """Accept internal physical-angle targets for the public gripper DOF.

        The ROS bridge converts the normalized ``JointState.position`` value
        before calling this controller.
        """

        if len(names) != len(positions):
            raise ValueError("Joint command name and position arrays must have equal length")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate gripper joint command: {PUBLIC_GRIPPER_NAME}")
        angle_rad = None
        for name, position in zip(names, positions):
            if name != PUBLIC_GRIPPER_NAME:
                raise ValueError(
                    f"Rflyarm supports only '{PUBLIC_GRIPPER_NAME}', got '{name}'"
                )
            angle_rad = self._validated_angle(position)
        if angle_rad is not None:
            self.set_angle(angle_rad)

    def position_errors(self) -> torch.Tensor:
        """Return physical measured-minus-commanded errors for all joints."""

        return self.master_direction_positions() - self.target

    def joint_state(self):
        """Return the one-DOF state as the internal physical master angle.

        The ROS bridge converts only the published position to the normalized
        public contract; controller consumers remain in radians.
        """

        all_positions = self._to_torch(self.robot.data.joint_pos)
        all_velocities = self._to_torch(self.robot.data.joint_vel)
        try:
            all_efforts = self._to_torch(self.robot.data.applied_torque)
        except Exception:
            all_efforts = torch.zeros_like(all_positions)
        master_id = self.joint_ids[0].to(dtype=torch.long)
        position = all_positions[:, master_id][0]
        return (
            [PUBLIC_GRIPPER_NAME],
            [float(position.item())],
            [float(all_velocities[0, master_id].item())],
            [float(all_efforts[0, master_id].item())],
        )
