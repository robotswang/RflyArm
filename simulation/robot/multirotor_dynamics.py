"""Virtual six-rotor dynamics for the Rflyarm articulation."""

from __future__ import annotations

import torch

from isaaclab.utils import instantiate
from isaaclab_contrib.actuators import ThrusterCfg
from isaaclab_contrib.utils.types import MultiRotorActions

from simulation.robot.spec import (
    ALLOCATION_MATRIX,
    MAX_THRUST_N,
    ROTOR_DIRECTIONS as ROTOR_DIRECTIONS,
    ROTOR_NAMES,
    THRUST_CONSTANT_RPS,
)


class MultirotorDynamics:
    """Apply an Isaac Lab Contrib thruster model to a standard articulation.

    Isaac Lab's ``Multirotor`` asset intentionally rejects regular arm joints.
    Rflyarm therefore remains a normal ``Articulation`` and composes the official
    ``Thruster`` actuator with its joint actuators here.
    """

    def __init__(self, robot, dt: float):
        self.robot = robot
        self.device = robot.device
        body_ids, body_names = robot.find_bodies(["flight_base"], preserve_order=True)
        if body_names != ["flight_base"]:
            raise RuntimeError(
                f"Expected one flight body named 'flight_base', got {body_names}"
            )
        self.body_ids = torch.tensor(body_ids, device=self.device, dtype=torch.int32)

        self.allocation = torch.tensor(ALLOCATION_MATRIX, device=self.device, dtype=torch.float32)
        self.inverse_allocation = torch.linalg.pinv(self.allocation)
        mass = self._to_torch(robot.data.body_mass).sum(dim=1, keepdim=True)
        hover_thrust = mass * 9.81 / 6.0
        hover_rps = torch.sqrt(hover_thrust / THRUST_CONSTANT_RPS).repeat(1, 6)

        cfg = ThrusterCfg(
            dt=float(dt),
            thrust_range=(0.0, MAX_THRUST_N),
            thrust_const_range=(THRUST_CONSTANT_RPS, THRUST_CONSTANT_RPS),
            tau_inc_range=(0.02, 0.02),
            tau_dec_range=(0.04, 0.04),
            torque_to_thrust_ratio=0.02,
            max_thrust_rate=100000.0,
            thruster_names_expr=ROTOR_NAMES,
        )
        self.thruster = instantiate(
            cfg,
            thruster_names=ROTOR_NAMES,
            thruster_ids=slice(None),
            num_envs=robot.num_instances,
            device=self.device,
            init_thruster_rps=hover_rps,
        )
        self.last_target = hover_thrust.repeat(1, 6)
        self.last_applied = self.last_target.clone()

    def _to_torch(self, array) -> torch.Tensor:
        value = getattr(array, "torch", array)
        return value.to(self.device) if torch.is_tensor(value) else torch.as_tensor(value, device=self.device)

    def allocate_wrench(self, wrench_b: torch.Tensor) -> torch.Tensor:
        """Preserve collective thrust [N] while desaturating requested torque.

        Clipping negative rotor forces independently adds unintended lift during
        large attitude corrections. Reduce the torque contribution uniformly
        instead, keeping all motors feasible and the requested collective intact.
        """
        collective = (wrench_b[:, 2:3] / 6.0).clamp(0.0, MAX_THRUST_N)
        delta = wrench_b[:, 3:] @ self.inverse_allocation[:, 3:].T
        delta = delta - delta.mean(dim=1, keepdim=True)
        upper = torch.where(delta > 1.0e-7, (MAX_THRUST_N - collective) / delta.clamp(min=1.0e-7), torch.ones_like(delta))
        lower = torch.where(delta < -1.0e-7, collective / (-delta).clamp(min=1.0e-7), torch.ones_like(delta))
        self.last_allocation_scale = torch.minimum(upper, lower).amin(dim=1, keepdim=True).clamp(0.0, 1.0)
        return (collective + self.last_allocation_scale * delta).clamp(0.0, MAX_THRUST_N)

    def apply_wrench(self, wrench_b: torch.Tensor, *, preserve_collective: bool = False) -> None:
        """Allocate and apply a body-frame wrench for the next physics step."""
        if preserve_collective:
            self.last_target = self.allocate_wrench(wrench_b)
        else:
            # Retain the allocation used to tune the existing pose/linear
            # controller. Angular control enables collective preservation
            # together with its bounded attitude recovery loop.
            self.last_target = torch.clamp(wrench_b @ self.inverse_allocation.T, 0.0, MAX_THRUST_N)
        action = MultiRotorActions(thrusts=self.last_target, thruster_indices=slice(None))
        self.last_applied = self.thruster.compute(action).thrusts
        applied_wrench = self.last_applied @ self.allocation.T

        self.robot.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=applied_wrench[:, None, :3],
            torques=applied_wrench[:, None, 3:],
            body_ids=self.body_ids,
            is_global=False,
        )

    def idle(self) -> None:
        """Disarm virtual rotors without applying a body wrench."""

        self.last_target.zero_()
        self.last_applied.zero_()
