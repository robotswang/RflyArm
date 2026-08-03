"""Purely visual USD-propeller synchronization driven by applied thrust."""

from __future__ import annotations

import math

import torch

from simulation.robot.spec import MAX_THRUST_N, ROTOR_DIRECTIONS


VISUAL_IDLE_RAD_S = 10.0
VISUAL_MAX_RAD_S = 80.0
ACTIVE_THRUST_N = 1.0


class RotorVisualizer:
    """Animate six visual USD propellers without altering PhysX dynamics."""

    def __init__(self, stage, rotor_visuals_root: str, device):
        self.stage = stage
        self.device = device
        self.rotate_attributes = []
        for index in range(1, 7):
            path = f"{rotor_visuals_root}/rotor_{index}"
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(f"Visual rotor prim not found: {path}")
            rotate = prim.GetAttribute("xformOp:rotateZ")
            if not rotate.IsValid():
                raise RuntimeError(f"Visual rotor has no rotateZ op: {path}")
            self.rotate_attributes.append(rotate)
        self.directions = torch.tensor(ROTOR_DIRECTIONS, device=self.device, dtype=torch.float32).reshape(1, 6)
        self.angles = torch.zeros((1, 6), device=self.device, dtype=torch.float32)
        self.angular_velocity = torch.zeros_like(self.angles)
        self.cumulative_rotation = torch.zeros_like(self.angles)

    def advance(self, applied_thrust: torch.Tensor, dt: float) -> None:
        """Advance visual phase on the simulation device without touching USD."""

        thrust = torch.clamp(applied_thrust, 0.0, MAX_THRUST_N)
        speed_ratio = torch.sqrt(thrust / MAX_THRUST_N)
        speed = VISUAL_IDLE_RAD_S + (VISUAL_MAX_RAD_S - VISUAL_IDLE_RAD_S) * speed_ratio
        speed = torch.where(thrust > ACTIVE_THRUST_N, speed, torch.zeros_like(speed))
        self.angular_velocity = speed * self.directions

        delta = self.angular_velocity * float(dt)
        self.cumulative_rotation += delta
        self.angles = torch.remainder(self.angles + delta + math.pi, 2.0 * math.pi) - math.pi

    def sync_to_usd(self) -> None:
        """Copy the six display angles to USD at render cadence."""

        for angle, attribute in zip(self.angles[0].detach().cpu().tolist(), self.rotate_attributes):
            attribute.Set(math.degrees(float(angle)))

    def update(self, applied_thrust: torch.Tensor, dt: float) -> None:
        """Advance and immediately synchronize (compatibility helper)."""

        self.advance(applied_thrust, dt)
        self.sync_to_usd()

    def position_error(self) -> torch.Tensor:
        """Return wrapped USD-angle minus commanded-angle error."""
        measured = torch.tensor(
            [math.radians(float(attribute.Get())) for attribute in self.rotate_attributes],
            device=self.device,
            dtype=self.angles.dtype,
        ).reshape(1, 6)
        return torch.remainder(measured - self.angles + math.pi, 2.0 * math.pi) - math.pi
