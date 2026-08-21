"""Custom action terms for free-flight bulb removal."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.utils.io_descriptors import GenericActionIODescriptor
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils.configclass import configclass

from .multirotor_dynamics import MultirotorDynamics
from .flight_controller import FlightControllerAction, FlightControllerActionCfg
from .spec import (
    FLIGHT_BODY_NAME,
    MAX_THRUST_N,
    ROTOR_NAMES,
    ROTOR_TAU_DECREASE_S,
    ROTOR_TAU_INCREASE_S,
)


class AbsoluteBodyWrenchAction(ActionTerm):
    r"""Apply four policy outputs directly as an absolute body wrench.

    The action is expressed directly in SI units and ordered as

    .. math::

       a = [F_z\;[\mathrm{N}],\;\tau_x\;[\mathrm{N\,m}],\;
            \tau_y\;[\mathrm{N\,m}],\;\tau_z\;[\mathrm{N\,m}]].

    There is no clipping, mass-dependent mapping, gravity compensation,
    geometric controller, feedback loop, or residual command in this action
    term.  The requested wrench is allocated to six bounded non-negative rotor
    thrusts and applied on every physics substep.  Consequently, a zero action
    is a zero physical wrench.
    """

    cfg: "AbsoluteBodyWrenchActionCfg"

    def __init__(self, cfg: "AbsoluteBodyWrenchActionCfg", env) -> None:
        super().__init__(cfg, env)

        self._raw_actions = torch.zeros((self.num_envs, 4), device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)

        sim_dt = float(env.sim.cfg.dt)
        self._dynamics = MultirotorDynamics(
            self._asset,
            dt=sim_dt,
            body_name=cfg.body_name,
            max_thrust_n=cfg.max_rotor_thrust_n,
            tau_increase_s=cfg.rotor_tau_increase_s,
            tau_decrease_s=cfg.rotor_tau_decrease_s,
            initial_total_thrust_n=self._initial_total_thrust_n(),
        )
        AbsoluteBodyWrenchAction.reset(self, None)

    def _initial_total_thrust_n(self) -> torch.Tensor | None:
        return None

    @property
    def action_dim(self) -> int:
        return 4

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def IO_descriptor(self) -> GenericActionIODescriptor:
        """Describe the six rotor force channels for export and deployment."""

        super().IO_descriptor
        self._IO_descriptor.shape = (self.action_dim,)
        self._IO_descriptor.dtype = str(self.raw_actions.dtype)
        self._IO_descriptor.action_type = "ThrustAction"
        self._IO_descriptor.thruster_names = list(ROTOR_NAMES)
        self._IO_descriptor.scale = self._scale_n
        self._IO_descriptor.offset = self._offset_n
        self._IO_descriptor.clip = [list(self.thrust_clip_n)] * self.action_dim
        return self._IO_descriptor

    @property
    def processed_actions(self) -> torch.Tensor:
        """Direct ``[Fz, tau_x, tau_y, tau_z]`` commands in SI units."""

        return self._processed_actions

    @property
    def multirotor_dynamics(self) -> MultirotorDynamics:
        """Public handle used by observations and diagnostic scripts."""

        return self._dynamics

    @property
    def actual_rotor_thrusts(self) -> torch.Tensor:
        """Realized six-rotor thrust after motor dynamics, in newtons."""

        return self._dynamics.last_applied

    @property
    def target_rotor_thrusts(self) -> torch.Tensor:
        return self._dynamics.last_target

    @property
    def actual_wrench(self) -> torch.Tensor:
        return self._dynamics.last_applied_wrench

    @property
    def allocation_error(self) -> torch.Tensor:
        return self._dynamics.last_allocation_error

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"Expected body-wrench actions with shape {tuple(self._raw_actions.shape)}, "
                f"got {tuple(actions.shape)}"
            )
        self._raw_actions.copy_(actions)
        self._processed_actions.copy_(actions)

    def apply_actions(self) -> None:
        # ActionManager calls this once per physics substep, not merely once per
        # policy step.  Motor state and body wrench therefore evolve at sim.dt.
        self._dynamics.apply_wrench(self._processed_actions)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._dynamics.reset_idx(ids)

    def reset_idx(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        """Explicit alias for probes that reset only selected environments."""

        self.reset(env_ids)


@configclass
class AbsoluteBodyWrenchActionCfg(ActionTermCfg):
    """Configuration for :class:`AbsoluteBodyWrenchAction`."""

    class_type: type[ActionTerm] = AbsoluteBodyWrenchAction
    body_name: str = FLIGHT_BODY_NAME
    max_rotor_thrust_n: float = MAX_THRUST_N
    rotor_tau_increase_s: float = ROTOR_TAU_INCREASE_S
    rotor_tau_decrease_s: float = ROTOR_TAU_DECREASE_S


class HoverBodyWrenchAction(AbsoluteBodyWrenchAction):
    r"""Map a bounded four-dimensional hover action to a safe physical wrench.

    The policy action is ordered ``[collective, roll, pitch, yaw]`` and is
    clipped component-wise to ``[-1, 1]``.  Collective is mapped affinely to a
    configured thrust-to-weight interval, while the remaining components are
    scaled to bounded body torques.  The default interval corresponds to
    approximately ``+/-4 m/s^2`` vertical acceleration authority and makes a
    zero policy action request exactly one vehicle weight of collective thrust.
    This is a static action parameterization, not a feedback flight controller.
    """

    cfg: "HoverBodyWrenchActionCfg"

    def __init__(self, cfg: "HoverBodyWrenchActionCfg", env) -> None:
        self._hover_thrust_n: torch.Tensor
        super().__init__(cfg, env)
        self._torque_scale = torch.tensor(
            cfg.torque_scale_n_m, device=self.device, dtype=self._processed_actions.dtype
        ).reshape(1, 3)
        if torch.any(self._torque_scale <= 0.0):
            raise ValueError(f"torque_scale_n_m must be positive, got {cfg.torque_scale_n_m}")
        thrust_min, thrust_max = cfg.collective_thrust_to_weight_range
        if not 0.0 <= thrust_min < thrust_max:
            raise ValueError(
                "collective_thrust_to_weight_range must satisfy "
                f"0 <= min < max, got {cfg.collective_thrust_to_weight_range}"
            )
        self._collective_min = float(thrust_min)
        self._collective_span = float(thrust_max - thrust_min)
        self._normalization_wrench_scale = torch.cat(
            (self._hover_thrust_n[:1, None], self._torque_scale), dim=-1
        )
        self._rotor_thrust_observation_scale_n = (
            float(thrust_max) * self._hover_thrust_n / 6.0
        ).clamp_min(1.0e-6)
        self.reset(None)

    def _initial_total_thrust_n(self) -> torch.Tensor:
        body_mass = getattr(self._asset.data.body_mass, "torch", self._asset.data.body_mass)
        total_mass = torch.as_tensor(body_mass, device=self.device, dtype=torch.float32).sum(dim=1)
        self._hover_thrust_n = total_mass * float(self.cfg.gravity_m_s2)
        return self._hover_thrust_n

    @property
    def normalization_wrench_scale(self) -> torch.Tensor:
        """Task-level physical scale for normalized allocation-error rewards."""

        return self._normalization_wrench_scale

    @property
    def rotor_thrust_observation_scale_n(self) -> torch.Tensor:
        """Per-environment rotor scale spanning the configured collective range."""

        return self._rotor_thrust_observation_scale_n

    def normalized_to_wrench(self, actions: torch.Tensor) -> torch.Tensor:
        """Convert normalized actions to ``[Fz, tau_x, tau_y, tau_z]`` in SI units."""

        bounded = torch.clamp(actions, -1.0, 1.0)
        wrench = torch.empty_like(bounded)
        collective_ratio = self._collective_min + 0.5 * (bounded[:, 0] + 1.0) * self._collective_span
        wrench[:, 0] = collective_ratio * self._hover_thrust_n
        wrench[:, 1:] = bounded[:, 1:] * self._torque_scale
        return wrench

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"Expected hover actions with shape {tuple(self._raw_actions.shape)}, "
                f"got {tuple(actions.shape)}"
            )
        if not bool(torch.isfinite(actions).all().item()):
            raise ValueError("Hover body-wrench action contains NaN or Inf")
        self._raw_actions.copy_(torch.clamp(actions, -1.0, 1.0))
        self._processed_actions.copy_(self.normalized_to_wrench(self._raw_actions))

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = 0.0
        if hasattr(self, "_collective_span"):
            self._processed_actions[ids] = self.normalized_to_wrench(self._raw_actions)[ids]
        else:
            self._processed_actions[ids] = 0.0
        self._dynamics.reset_idx(ids)


@configclass
class HoverBodyWrenchActionCfg(AbsoluteBodyWrenchActionCfg):
    """Configuration for bounded, hover-centered wrench control."""

    class_type: type[ActionTerm] = HoverBodyWrenchAction
    gravity_m_s2: float = 9.81
    collective_thrust_to_weight_range: tuple[float, float] = (
        1.0 - 4.0 / 9.81,
        1.0 + 4.0 / 9.81,
    )
    torque_scale_n_m: tuple[float, float, float] = (0.5, 0.5, 0.2)


class DirectRotorThrustAction(ActionTerm):
    r"""Apply six affine absolute-thrust actions.

    This follows Isaac Lab's ARL ``ThrustAction`` contract: the policy emits
    an unconstrained scalar per rotor, the action term computes

    .. math::

       T_i = \operatorname{clip}(s a_i + o, T_{min}, T_{max}),

    where all quantities after processing are physical thrusts in newtons.
    The action order is fixed by :data:`ROTOR_NAMES`.  The scale, offset and
    clip values are fixed task configuration, not a per-environment
    ``mg/6`` normalization.
    """

    cfg: "DirectRotorThrustActionCfg"

    def __init__(self, cfg: "DirectRotorThrustActionCfg", env) -> None:
        super().__init__(cfg, env)
        self._raw_actions = torch.zeros(
            (self.num_envs, len(ROTOR_NAMES)), device=self.device, dtype=torch.float32
        )
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._scale_n = float(cfg.scale)
        self._offset_n = float(cfg.offset)
        self._clip_min_n = float(cfg.clip[0])
        self._clip_max_n = float(cfg.clip[1])
        if not self._scale_n > 0.0:
            raise ValueError(f"scale must be positive, got {cfg.scale}")
        if not 0.0 <= self._clip_min_n < self._clip_max_n:
            raise ValueError(f"clip must satisfy 0 <= min < max, got {cfg.clip}")
        if not self._clip_min_n <= self._offset_n <= self._clip_max_n:
            raise ValueError(
                f"offset must lie inside clip bounds, got offset={cfg.offset}, clip={cfg.clip}"
            )
        self._dynamics = MultirotorDynamics(
            self._asset,
            dt=float(env.sim.cfg.dt),
            body_name=cfg.body_name,
            max_thrust_n=cfg.max_rotor_thrust_n,
            tau_increase_s=cfg.rotor_tau_increase_s,
            tau_decrease_s=cfg.rotor_tau_decrease_s,
            initial_total_thrust_n=self._offset_n * len(ROTOR_NAMES),
        )
        self.reset(None)

    @property
    def action_dim(self) -> int:
        return len(ROTOR_NAMES)

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Direct per-rotor target thrusts in newtons."""

        return self._processed_actions

    @property
    def multirotor_dynamics(self) -> MultirotorDynamics:
        return self._dynamics

    @property
    def actual_rotor_thrusts(self) -> torch.Tensor:
        return self._dynamics.last_applied

    @property
    def target_rotor_thrusts(self) -> torch.Tensor:
        return self._dynamics.last_target

    @property
    def scale_n(self) -> float:
        """Affine action scale in newtons."""

        return self._scale_n

    @property
    def offset_n(self) -> float:
        """Affine action offset in newtons."""

        return self._offset_n

    @property
    def thrust_clip_n(self) -> tuple[float, float]:
        """Processed per-rotor thrust bounds in newtons."""

        return self._clip_min_n, self._clip_max_n

    @property
    def actual_wrench(self) -> torch.Tensor:
        return self._dynamics.last_applied_wrench

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"Expected direct rotor actions with shape {tuple(self._raw_actions.shape)}, "
                f"got {tuple(actions.shape)}"
            )
        if not bool(torch.isfinite(actions).all().item()):
            raise ValueError("Direct rotor action contains NaN or Inf")

        # Match the reference ARL action term: preserve the raw policy action,
        # then apply the affine SI-unit mapping and final physical clipping.
        self._raw_actions.copy_(actions)
        self._processed_actions.copy_(self._raw_actions * self._scale_n + self._offset_n)
        self._processed_actions.clamp_(min=self._clip_min_n, max=self._clip_max_n)

    def apply_actions(self) -> None:
        self._dynamics.apply_rotor_thrusts(self._processed_actions)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = self._offset_n
        self._dynamics.reset_idx(ids)

    def reset_idx(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        self.reset(env_ids)


@configclass
class DirectRotorThrustActionCfg(ActionTermCfg):
    """Configuration for six-rotor absolute thrust control.

    ``scale`` and ``offset`` are physical values in newtons, following the
    reference ARL ``ThrustActionCfg``.  The defaults provide a fixed
    ``12*a + 12 N`` command range for the current RFlyArm model; no runtime
    mass or ``T_hover=mg/6`` normalization is used.
    """

    class_type: type[ActionTerm] = DirectRotorThrustAction
    body_name: str = FLIGHT_BODY_NAME
    scale: float = 12.0
    offset: float = 12.0
    clip: tuple[float, float] = (0.0, 24.0)
    max_rotor_thrust_n: float = MAX_THRUST_N
    rotor_tau_increase_s: float = ROTOR_TAU_INCREASE_S
    rotor_tau_decrease_s: float = ROTOR_TAU_DECREASE_S


# Short aliases keep environment configuration readable while retaining the
# unambiguous class name in exported IO metadata.
AbsoluteWrenchAction = AbsoluteBodyWrenchAction
AbsoluteWrenchActionCfg = AbsoluteBodyWrenchActionCfg


__all__ = [
    "AbsoluteBodyWrenchAction",
    "AbsoluteBodyWrenchActionCfg",
    "AbsoluteWrenchAction",
    "AbsoluteWrenchActionCfg",
    "HoverBodyWrenchAction",
    "HoverBodyWrenchActionCfg",
    "DirectRotorThrustAction",
    "DirectRotorThrustActionCfg",
    "FlightControllerAction",
    "FlightControllerActionCfg",
]
