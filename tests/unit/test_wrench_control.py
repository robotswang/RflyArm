"""Check the virtual propulsion interface without a running ROS graph or Kit app."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from simulation.engine.vehicle import Vehicle
from simulation.robot.spec import MAX_THRUST_N, THRUST_CONSTANT_RPS
from simulation.ros.wrench_control import body_wrench, rotor_state


def test_wrench_command_axes_units_and_frame():
    message = SimpleNamespace(
        header=SimpleNamespace(frame_id="flight_base"),
        wrench=SimpleNamespace(
            force=SimpleNamespace(x=0.0, y=0.0, z=300.0),
            torque=SimpleNamespace(x=-0.1, y=0.1, z=0.2),
        ),
    )
    assert body_wrench(message) == (0.0, 0.0, 300.0, -0.1, 0.1, 0.2)
    for field, name, value in [
        (message.header, "frame_id", "map"),
        (message.wrench.force, "x", 1.0),
        (message.wrench.force, "y", -1.0),
        (message.wrench.force, "z", -1.0),
        (message.wrench.torque, "x", float("nan")),
        (message.wrench.torque, "z", float("inf")),
    ]:
        old = getattr(field, name)
        setattr(field, name, value)
        with pytest.raises(ValueError):
            body_wrench(message)
        setattr(field, name, old)


def test_controller_priority_and_timeout(monkeypatch):
    vehicle = Vehicle.__new__(Vehicle)
    vehicle.dynamics = Mock(last_applied=torch.zeros(1, 6))
    vehicle.flight = Mock(preserve_collective_thrust=False, platform_locked=False)
    vehicle.active = False
    vehicle._wrench = None
    vehicle.control_mode = "internal"
    wrench = (0.0, 0.0, 300.0, 0.0, 1.0, 0.0)
    assert vehicle.active_controller == "locked"
    with pytest.raises(ValueError):
        vehicle.command_wrench(wrench)
    vehicle.active = True
    with pytest.raises(ValueError):
        vehicle.command_wrench(wrench)
    vehicle.configure_flight("wrench", [0] * 3, [0] * 3, 1.0)
    monkeypatch.setattr("simulation.engine.vehicle.time.monotonic", lambda: 3.0)
    vehicle.flight.platform_locked = True
    with pytest.raises(ValueError):
        vehicle.command_wrench(wrench)
    vehicle.flight.platform_locked = False
    vehicle.command_wrench(wrench)
    vehicle._update_flight()
    assert vehicle.active_controller == "wrench"
    vehicle.flight.compute.assert_not_called()
    applied = vehicle.dynamics.apply_wrench.call_args
    assert applied.args[0].tolist() == [list(wrench)]
    assert applied.kwargs["preserve_collective"]
    monkeypatch.setattr("simulation.engine.vehicle.time.monotonic", lambda: 3.5)
    vehicle._update_flight()
    assert vehicle.active_controller == "internal"
    vehicle.flight.hold_current_pose.assert_called_once()
    vehicle.flight.compute.assert_called_once()
    vehicle.command_wrench(wrench)
    vehicle.configure_flight("internal", [0] * 3, [0] * 3, 1.0)
    assert vehicle.active_controller == "internal"
    assert vehicle.flight.hold_current_pose.call_count == 2


def test_rotor_response_limit_and_disturbance():
    pytest.importorskip("isaaclab")
    from simulation.robot.multirotor_dynamics import MultirotorDynamics

    robot = Mock(device="cpu", num_instances=1)
    robot.find_bodies.return_value = ([0], ["flight_base"])
    robot.data.body_mass = torch.tensor([[30.0]])
    robot.data.body_com_vel_w = torch.tensor([[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
    dynamics = MultirotorDynamics(robot, dt=0.004)
    vehicle = SimpleNamespace(dynamics=dynamics, active=True, active_controller="wrench")
    add = robot.instantaneous_wrench_composer.add_forces_and_torques_index
    dynamics.apply_environment()
    add.assert_not_called()
    dynamics.configure_environment([3, 0, 0], [0, 1, 0], 0.5)
    dynamics.apply_wrench(torch.tensor([[0., 0., 10000., 0., 0., 0.]]), preserve_collective=True)
    source = add.call_args.kwargs
    assert source["is_global"]
    assert source["forces"].reshape(3).tolist() == pytest.approx([0.245, 1, 0])
    state = rotor_state(vehicle)
    assert state["target_n"] == pytest.approx([MAX_THRUST_N / 2] * 6)
    assert all(state["saturated"])
    assert all(0.0 < f < state["limit_n"] for f in state["thrust_n"])
    assert [v ** 2 * THRUST_CONSTANT_RPS for v in state["rps"]] == pytest.approx(state["thrust_n"])
    dynamics.idle()
    vehicle.active = False
    assert rotor_state(vehicle)["thrust_n"] == [0.0] * 6
    assert not any(rotor_state(vehicle)["saturated"])
