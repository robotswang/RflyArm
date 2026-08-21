"""Six-rotor allocation and motor dynamics for the free RFlyArm base."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab_contrib.actuators import Thruster, ThrusterCfg
from isaaclab_contrib.utils.types import MultiRotorActions

from .spec import (
    FLIGHT_BODY_NAME,
    MAX_THRUST_N,
    ROTOR_NAMES,
    ROTOR_TAU_DECREASE_S,
    ROTOR_TAU_INCREASE_S,
    THRUST_CONSTANT_RPS,
    WRENCH_ALLOCATION_MATRIX,
)


class MultirotorDynamics:
    """Allocate a four-dimensional body wrench to six physical rotor thrusts.

    The requested wrench is ordered ``[Fz, tau_x, tau_y, tau_z]`` in SI units.
    The Moore-Penrose solution is clamped to the non-negative physical rotor
    interval, so infeasible requested wrenches are realized by their bounded
    allocation and exposed through ``last_allocation_error``.  The force
    applied to ``flight_base`` is ``[0, 0, Fz]`` in its body frame.
    """

    def __init__(
        self,
        robot,
        dt: float,
        *,
        body_name: str = FLIGHT_BODY_NAME,
        max_thrust_n: float = MAX_THRUST_N,
        tau_increase_s: float = ROTOR_TAU_INCREASE_S,
        tau_decrease_s: float = ROTOR_TAU_DECREASE_S,
        initial_total_thrust_n: torch.Tensor | None = None,
    ) -> None:
        self.robot = robot
        self.device = robot.device
        self.dt = float(dt)
        if self.dt <= 0.0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if max_thrust_n <= 0.0:
            raise ValueError(f"max_thrust_n must be positive, got {max_thrust_n}")

        body_ids, body_names = robot.find_bodies([body_name], preserve_order=True)
        if body_names != [body_name]:
            raise RuntimeError(f"Expected one flight body named {body_name!r}, got {body_names}")
        self.body_ids = torch.as_tensor(body_ids, device=self.device, dtype=torch.int32)

        self.allocation = torch.tensor(
            WRENCH_ALLOCATION_MATRIX,
            device=self.device,
            dtype=torch.float32,
        )
        if int(torch.linalg.matrix_rank(self.allocation).item()) != 4:
            raise RuntimeError("RFlyArm rotor allocation matrix must have rank four")
        self.inverse_allocation = torch.linalg.pinv(self.allocation)
        self.max_rotor_thrust_n = float(max_thrust_n)
        self.wrench_scale = (
            torch.sum(torch.abs(self.allocation), dim=1) * self.max_rotor_thrust_n
        )

        if initial_total_thrust_n is None:
            init_rps = torch.zeros(
                (robot.num_instances, len(ROTOR_NAMES)), device=self.device, dtype=torch.float32
            )
        else:
            total_thrust = torch.as_tensor(
                initial_total_thrust_n, device=self.device, dtype=torch.float32
            )
            if total_thrust.numel() == 1:
                total_thrust = total_thrust.expand(robot.num_instances)
            elif total_thrust.numel() == robot.num_instances:
                total_thrust = total_thrust.reshape(robot.num_instances)
            else:
                raise ValueError(
                    "initial_total_thrust_n must be a scalar or contain one value "
                    f"per environment; got shape {tuple(total_thrust.shape)} for "
                    f"{robot.num_instances} environments"
                )
            total_thrust = total_thrust.unsqueeze(-1)
            per_rotor_thrust = total_thrust.clamp_min(0.0) / float(len(ROTOR_NAMES))
            init_rps = torch.sqrt(per_rotor_thrust / float(THRUST_CONSTANT_RPS)).repeat(
                1, len(ROTOR_NAMES)
            )

        cfg = ThrusterCfg(
            dt=self.dt,
            thrust_range=(0.0, float(max_thrust_n)),
            thrust_const_range=(THRUST_CONSTANT_RPS, THRUST_CONSTANT_RPS),
            tau_inc_range=(float(tau_increase_s), float(tau_increase_s)),
            tau_dec_range=(float(tau_decrease_s), float(tau_decrease_s)),
            torque_to_thrust_ratio=0.02,
            max_thrust_rate=100000.0,
            thruster_names_expr=list(ROTOR_NAMES),
        )
        self.thruster = Thruster(
            cfg=cfg,
            thruster_names=list(ROTOR_NAMES),
            thruster_ids=slice(None),
            num_envs=robot.num_instances,
            device=self.device,
            init_thruster_rps=init_rps,
        )

        self.last_requested_wrench = torch.zeros(
            (robot.num_instances, 4), device=self.device, dtype=torch.float32
        )
        self.last_target = torch.zeros(
            (robot.num_instances, len(ROTOR_NAMES)), device=self.device, dtype=torch.float32
        )
        self.last_applied = self.thruster.curr_thrust.clone()
        self.last_target_wrench = self.last_target @ self.allocation.T
        self.last_applied_wrench = self.last_applied @ self.allocation.T
        self.last_allocation_error = torch.zeros_like(self.last_requested_wrench)

    def allocate(self, wrench_b: torch.Tensor) -> torch.Tensor:
        """Return bounded per-rotor targets for ``[Fz, tau_x, tau_y, tau_z]``."""

        if wrench_b.shape != (self.robot.num_instances, 4):
            raise ValueError(
                "wrench_b must have shape "
                f"({self.robot.num_instances}, 4), got {tuple(wrench_b.shape)}"
            )
        # Clamping a pseudo-inverse solution rotor-by-rotor destroys its
        # zero-sum torque component and turns an infeasible torque request into
        # an unintended collective-force step.  Start from equal collective
        # thrust, then desaturate zero-sum roll/pitch and yaw contributions.
        # Roll/pitch has priority because it keeps the vehicle upright; yaw
        # receives only the actuator margin that remains.
        collective = wrench_b[:, :1].clamp(
            min=0.0,
            max=float(len(ROTOR_NAMES)) * self.max_rotor_thrust_n,
        )
        target = (collective / float(len(ROTOR_NAMES))).expand(-1, len(ROTOR_NAMES)).clone()

        roll_pitch_wrench = torch.zeros_like(wrench_b)
        roll_pitch_wrench[:, 1:3] = wrench_b[:, 1:3]
        roll_pitch_target = roll_pitch_wrench @ self.inverse_allocation.T
        roll_pitch_scale = self._available_scale(target, roll_pitch_target)
        target += roll_pitch_scale * roll_pitch_target

        yaw_wrench = torch.zeros_like(wrench_b)
        yaw_wrench[:, 3] = wrench_b[:, 3]
        yaw_target = yaw_wrench @ self.inverse_allocation.T
        yaw_scale = self._available_scale(target, yaw_target)
        target += yaw_scale * yaw_target
        return target.clamp(min=self.thruster.min_thrust, max=self.thruster.max_thrust)

    def _available_scale(self, current: torch.Tensor, increment: torch.Tensor) -> torch.Tensor:
        """Largest per-environment scale in ``[0, 1]`` keeping all rotors bounded."""

        lower_scale = torch.where(
            increment < 0.0,
            (current - float(self.thruster.min_thrust)) / (-increment).clamp_min(1.0e-8),
            torch.full_like(increment, torch.inf),
        )
        upper_scale = torch.where(
            increment > 0.0,
            (float(self.thruster.max_thrust) - current) / increment.clamp_min(1.0e-8),
            torch.full_like(increment, torch.inf),
        )
        scale = torch.minimum(lower_scale, upper_scale).amin(dim=1, keepdim=True)
        return scale.clamp(min=0.0, max=1.0)

    def apply_wrench(self, wrench_b: torch.Tensor) -> None:
        """Advance all motors and apply their realized wrench for one physics step."""

        self.last_requested_wrench.copy_(wrench_b)
        self.last_target.copy_(self.allocate(wrench_b))
        self.last_target_wrench.copy_(self.last_target @ self.allocation.T)
        self.last_allocation_error.copy_(self.last_target_wrench - self.last_requested_wrench)

        action = MultiRotorActions(thrusts=self.last_target, thruster_indices=slice(None))
        self.last_applied.copy_(self.thruster.compute(action).thrusts)
        self.last_applied_wrench.copy_(self.last_applied @ self.allocation.T)

        force_b = torch.zeros(
            (self.robot.num_instances, 1, 3),
            device=self.device,
            dtype=self.last_applied.dtype,
        )
        force_b[:, 0, 2] = self.last_applied_wrench[:, 0]
        torque_b = self.last_applied_wrench[:, None, 1:]
        self.robot.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=force_b,
            torques=torque_b,
            body_ids=self.body_ids,
            is_global=False,
        )

    def apply_rotor_thrusts(self, rotor_thrusts: torch.Tensor) -> None:
        """Advance motors from direct per-rotor targets and apply the realized wrench.

        This path deliberately skips wrench allocation.  The allocation matrix is
        still used only to reconstruct the physical body wrench generated by the
        six rotor thrusts, including reaction torque signs.
        """

        expected_shape = (self.robot.num_instances, len(ROTOR_NAMES))
        if rotor_thrusts.shape != expected_shape:
            raise ValueError(
                "rotor_thrusts must have shape "
                f"{expected_shape}, got {tuple(rotor_thrusts.shape)}"
            )

        self.last_target.copy_(
            torch.clamp(rotor_thrusts, min=self.thruster.min_thrust, max=self.thruster.max_thrust)
        )
        self.last_target_wrench.copy_(self.last_target @ self.allocation.T)
        self.last_requested_wrench.copy_(self.last_target_wrench)
        self.last_allocation_error.zero_()

        action = MultiRotorActions(thrusts=self.last_target, thruster_indices=slice(None))
        self.last_applied.copy_(self.thruster.compute(action).thrusts)
        self.last_applied_wrench.copy_(self.last_applied @ self.allocation.T)

        force_b = torch.zeros(
            (self.robot.num_instances, 1, 3),
            device=self.device,
            dtype=self.last_applied.dtype,
        )
        force_b[:, 0, 2] = self.last_applied_wrench[:, 0]
        torque_b = self.last_applied_wrench[:, None, 1:]
        self.robot.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=force_b,
            torques=torque_b,
            body_ids=self.body_ids,
            is_global=False,
        )

    def reset_idx(self, env_ids: Sequence[int] | torch.Tensor | slice | None) -> None:
        """Independently restore selected motors and diagnostics to zero."""

        ids = slice(None) if env_ids is None else env_ids
        self.thruster.reset_idx(ids)
        self.last_target[ids] = 0.0
        # reset_idx computes this from the same initial RPS, so retain the
        # actuator's exact state rather than assuming an ideal coefficient.
        self.last_applied[ids] = self.thruster.curr_thrust[ids]
        self.last_target_wrench[ids] = self.last_target[ids] @ self.allocation.T
        self.last_applied_wrench[ids] = self.last_applied[ids] @ self.allocation.T
        self.last_requested_wrench[ids] = 0.0
        self.last_allocation_error[ids] = 0.0

    def idle(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        """Disarm selected rotors; intended for shutdown/probes, not episode reset."""

        ids = slice(None) if env_ids is None else env_ids
        self.thruster.curr_thrust[ids] = 0.0
        self.last_target[ids] = 0.0
        self.last_applied[ids] = 0.0
        self.last_requested_wrench[ids] = 0.0
        self.last_target_wrench[ids] = 0.0
        self.last_applied_wrench[ids] = 0.0
        self.last_allocation_error[ids] = 0.0


__all__ = ["MultirotorDynamics"]
