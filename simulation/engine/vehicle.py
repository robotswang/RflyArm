"""Flight, arm and gripper control for a single Rflyarm articulation."""

from __future__ import annotations

import time

from simulation.engine.profile import RuntimeProfile


def joint_hold(robot, arm, gripper):
    """Do not fight the tendon/mimic solvers that resolve passive arm joints."""

    import torch

    all_ids = torch.arange(robot.num_joints, device=robot.device, dtype=torch.int32)
    locked = torch.ones(robot.num_joints, device=robot.device, dtype=torch.bool)
    for ids in (arm.joint_ids, arm.follower_joint_ids, gripper.joint_ids):
        locked[ids.to(dtype=torch.long)] = False
    joint_ids = all_ids[locked]
    target = torch.zeros(
        (robot.num_instances, joint_ids.numel()), device=robot.device, dtype=torch.float32
    )
    return joint_ids, target


class Vehicle:
    """Own the startup hold and the one-way takeoff transition."""

    def __init__(self, robot, dt: float, profile: RuntimeProfile, platform_joint):
        self.robot = robot
        self.reset(dt, profile, platform_joint)

    def reset(self, dt: float, profile: RuntimeProfile, platform_joint) -> None:
        """Rebuild controllers and discard stale commands without changing the articulation."""
        from simulation.robot.arm_controller import FlightArmController
        from simulation.robot.flight_controller import FlightController
        from simulation.robot.gripper_controller import FlightGripperController
        from simulation.robot.multirotor_dynamics import MultirotorDynamics

        robot = self.robot
        self.control_mode = "internal"
        self._wrench = None
        self.target = profile.target_xyzyaw
        self.active = profile.airborne
        lock = None
        if not self.active:
            from simulation.world.platform_lock import PlatformLock

            lock = PlatformLock(robot=robot, joint=platform_joint)
        self.flight = FlightController(robot=robot, dt=dt, target=self.target, platform_lock=lock)
        if profile.flight_tuning is not None:
            profile.flight_tuning.apply(self.flight)
        self.dynamics = MultirotorDynamics(robot=robot, dt=dt)
        if self.active:
            self.flight.set_target(self.target[:3], yaw=self.target[3])
            print(
                "[Rflyarm] airborne initialization active: "
                f"target={self.target[:3]} yaw={self.target[3]:.3f}; "
                "no platform FixedJoint; hover controller engaged"
            )
        else:
            self.flight.set_target(self.flight.state()[0][0], yaw=0.0)
            self.flight.lock_platform()
            self.dynamics.idle()

        if profile.arm_command_speed_rad_s is None:
            self.arm = FlightArmController(robot=robot)
        else:
            self.arm = FlightArmController(robot=robot, max_speed_rad_s=profile.arm_command_speed_rad_s)
        self.gripper = FlightGripperController(robot=robot)
        self.locked_ids, self.hold_target = joint_hold(robot, self.arm, self.gripper)

    def request_takeoff(self) -> bool:
        if self.active:
            return False
        self.flight.unlock_platform()
        self.flight.set_target(self.target[:3], yaw=self.target[3])
        self.active = True
        print(f"[Rflyarm] takeoff command accepted: target={self.target[:3]} yaw={self.target[3]:.3f}")
        return True

    def configure_flight(self, mode, wind_mps, external_force_n, battery_scale) -> None:
        """Set the requested controller and the virtual actuator/environment limits."""
        if mode != self.control_mode:
            self._release_wrench()
            self.control_mode = mode
        self.dynamics.configure_environment(wind_mps, external_force_n, battery_scale)

    def command_wrench(self, values) -> None:
        if not self.active or self.flight.platform_locked or self.control_mode != "wrench":
            raise ValueError("take off, unlock and select control_mode='wrench' first")
        self._wrench = self.dynamics.last_applied.new_tensor(values).reshape(1, 6)
        self._received_at = time.monotonic()

    def _release_wrench(self) -> None:
        if self._wrench is None:
            return
        # Discard any old pose/velocity references while transferring control.
        self._wrench = None
        if not self.flight.platform_locked:
            self.flight.hold_current_pose()

    def _update_flight(self) -> None:
        if self._wrench is not None and (
            self.flight.platform_locked or time.monotonic() - self._received_at >= 0.5
        ):
            self._release_wrench()
        if self._wrench is not None:
            self.dynamics.apply_wrench(self._wrench, preserve_collective=True)
        else:
            self.dynamics.apply_wrench(
                self.flight.compute(), preserve_collective=self.flight.preserve_collective_thrust
            )

    @property
    def active_controller(self) -> str:
        if not self.active or self.flight.platform_locked:
            return "locked"
        return "wrench" if self._wrench is not None else "internal"

    def update(self, dt: float) -> None:
        self.robot.set_joint_position_target_index(target=self.hold_target, joint_ids=self.locked_ids)
        self.arm.update(dt)
        self.gripper.update(dt)
        if self.active:
            self._update_flight()
        else:
            self.dynamics.idle()
