"""Controller for the six joints of the Rflyarm gripper."""

from __future__ import annotations

import math

import torch

from simulation.robot.spec import (
    GRIPPER_ANGLE_OFFSET_RAD,
    GRIPPER_ANGLE_SCALE_RAD,
    GRIPPER_JOINT_NAMES,
    GRIPPER_MAX_COMMAND,
    GRIPPER_MIN_COMMAND,
    GRIPPER_POSITION_SIGNS,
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
        # coordinates (r1=+0.5 rad and the five signed mimic coordinates).
        # Take that measured state as the controller's initial target instead
        # of injecting a command when the first simulation iteration runs.
        # This keeps the first published logical state at the scene-defined
        # open value (gripper=1.0) without a first-frame target jump.
        self.target = self.normalized_positions().clone()
        self.command = self.angle_to_command(self.target[:, 0]).to(
            device=self.device, dtype=torch.float32
        )

    @staticmethod
    def _validated_command(command: float) -> float:
        value = float(command)
        if not math.isfinite(value):
            raise ValueError("Gripper command must be finite")
        return max(GRIPPER_MIN_COMMAND, min(GRIPPER_MAX_COMMAND, value))

    @classmethod
    def command_to_angle(cls, command: float) -> float:
        """Clamp a finite logical command and convert it to the angular target."""

        command = cls._validated_command(command)
        return GRIPPER_ANGLE_OFFSET_RAD + GRIPPER_ANGLE_SCALE_RAD * command

    @staticmethod
    def angle_to_command(angle):
        return torch.clamp(
            (torch.as_tensor(angle) - GRIPPER_ANGLE_OFFSET_RAD) / GRIPPER_ANGLE_SCALE_RAD,
            GRIPPER_MIN_COMMAND,
            GRIPPER_MAX_COMMAND,
        )

    def _to_torch(self, array) -> torch.Tensor:
        value = getattr(array, "torch", array)
        return value.to(self.device) if torch.is_tensor(value) else torch.as_tensor(value, device=self.device)

    def _positions(self) -> torch.Tensor:
        return self._to_torch(self.robot.data.joint_pos)[:, self.joint_ids]

    def positions(self) -> torch.Tensor:
        """Return measured joint angles in :data:`GRIPPER_JOINT_NAMES` order."""

        return self._positions()

    def normalized_positions(self) -> torch.Tensor:
        """Return physical positions expressed in the master-joint direction."""

        return self._positions() * self.position_signs

    def set_command(self, command: float) -> float:
        """Accept a normalized command and stage the master target immediately."""

        command = self._validated_command(command)
        self.command = torch.full(
            (self.robot.num_instances,), command, device=self.device, dtype=torch.float32
        )
        self.target[:] = self.command_to_angle(command)
        self.robot.set_joint_position_target_index(
            target=self.target[:, :1],
            joint_ids=self.master_joint_id,
        )
        return command

    def set_named_targets(self, names, positions) -> None:
        """Accept the original ``JointState(name=['gripper'])`` command form."""

        if len(names) != len(positions):
            raise ValueError("Joint command name and position arrays must have equal length")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate gripper joint command: {PUBLIC_GRIPPER_NAME}")
        command = None
        for name, position in zip(names, positions):
            if name != PUBLIC_GRIPPER_NAME:
                raise ValueError(
                    f"Rflyarm supports only '{PUBLIC_GRIPPER_NAME}', got '{name}'"
                )
            command = self._validated_command(position)
        if command is not None:
            self.set_command(command)

    def position_errors(self) -> torch.Tensor:
        """Return normalized measured-minus-commanded errors for all joints."""

        return self.normalized_positions() - self.target

    def joint_state(self):
        """Return the old one-DOF public state, measured from the former master."""

        all_positions = self._to_torch(self.robot.data.joint_pos)
        all_velocities = self._to_torch(self.robot.data.joint_vel)
        try:
            all_efforts = self._to_torch(self.robot.data.applied_torque)
        except Exception:
            all_efforts = torch.zeros_like(all_positions)
        master_id = self.joint_ids[0].to(dtype=torch.long)
        position = self.angle_to_command(all_positions[:, master_id])[0]
        return (
            [PUBLIC_GRIPPER_NAME],
            [float(position.item())],
            [float(all_velocities[0, master_id].item())],
            [float(all_efforts[0, master_id].item())],
        )
