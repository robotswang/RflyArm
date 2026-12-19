"""Exercise command boundaries and acknowledgements without ROS or Isaac Sim."""

import json
from unittest.mock import Mock

import pytest

from simulation.engine.control import DEFAULTS, SimulationControl


@pytest.fixture
def control():
    return SimulationControl(0.004, "standard", Mock(), Mock(), Mock())


def send(control, channel="command", **payload):
    control.receive(channel, json.dumps(payload))
    return control.notify.call_args.args[0]


def advance(control):
    assert control.can_advance
    finished = control.count_step()
    control.after_publish(finished)
    return finished


def test_pause_step_exactly_then_resume(control):
    assert not advance(control)
    assert send(control, action="step")["result"] == "rejected"
    assert send(control, action="pause")["state"] == "paused"
    assert not control.can_advance
    status = send(control, action="step", steps=3, request_id="batch")
    assert (status["state"], status["remaining"], status["result"]) == ("stepping", 3, "accepted")
    assert not advance(control)
    assert send(control, action="resume")["result"] == "rejected"
    assert send(control, "config", seed=1)["result"] == "rejected"
    assert not advance(control)
    # The final acknowledgement must follow the last published sample.
    control.notify.reset_mock()
    assert control.count_step()
    assert not control.can_advance
    control.notify.assert_not_called()
    control.after_publish(True)
    status = control.notify.call_args.args[0]
    assert (status["request_id"], status["result"], status["state"]) == ("batch", "applied", "paused")
    assert (status["step"], status["sim_time_ns"]) == (4, 16_000_000)
    assert send(control, action="resume")["state"] == "running"
    assert not advance(control)


def test_pause_interrupts_batch_and_default_step_advances_once(control):
    send(control, action="pause")
    send(control, action="step", steps=10)
    advance(control)
    assert send(control, action="pause")["remaining"] == 0
    assert not control.can_advance
    send(control, action="step")
    assert advance(control)
    assert control.step_id == 2 and not control.can_advance


@pytest.mark.parametrize("steps", [0, True, 1.2, 10001])
def test_invalid_step_preserves_pause(control, steps):
    send(control, action="pause")
    status = send(control, action="step", steps=steps)
    assert status["result"] == "rejected" and not control.can_advance


def test_live_and_reset_configuration_keep_clock_and_reject_stale_episode(control):
    advance(control)
    status = send(control, "config", seed=7, mass_scale=1.2, light_scale=0.5)
    live = {**DEFAULTS, "seed": 7}
    control.configure.assert_called_once_with(live)
    assert status["config"] == live
    assert status["pending"] == {"mass_scale": 1.2, "light_scale": 0.5}
    # Returning a pending key to the live value cancels that change.
    send(control, "config", light_scale=1.0)
    control.configure.assert_called_once()
    control.reset.assert_not_called()
    status = send(control, action="reset", episode_id=0)
    active = {**live, "mass_scale": 1.2}
    control.reset.assert_called_once_with(active, 1, 4_000_000)
    assert status["config"] == active and status["pending"] == {}
    assert (status["episode_id"], status["step"], status["state"]) == (1, 0, "paused")
    assert send(control, action="resume", episode_id=0)["result"] == "rejected"
    assert send(control, "config", seed=8, episode_id=True)["result"] == "rejected"
    assert not control.can_advance and control.config == active
    send(control, action="step", episode_id=1)
    assert advance(control)
    assert control.sim_time_ns == 8_000_000 and control.step_id == 1


@pytest.mark.parametrize("bad", [
    {"wind_mps": [0, 1]}, {"gnss_enabled": 1}, {"sensor_delay_ms": 2.5},
    {"imu_noise_std": float("nan")}, {"battery_scale": float("inf")},
    {"initial_pose": [0, 0, 1, 0, 0, 0, 0]}, {"unexpected": True},
])
def test_mixed_invalid_config_changes_nothing(control, bad):
    send(control, "config", mass_scale=2)
    status = send(control, "config", seed=9, mass_scale=3, **bad)
    assert status["result"] == "rejected" and status["error"]
    assert status["config"] == DEFAULTS and status["pending"] == {"mass_scale": 2}
    control.configure.assert_not_called()
    assert control.can_advance


@pytest.mark.parametrize("operation", ["configure", "reset"])
@pytest.mark.parametrize("error", [RuntimeError, ValueError])
def test_application_error_blocks_motion_until_successful_reset(control, operation, error):
    send(control, "config", friction_scale=0.7)
    callback = getattr(control, operation)
    callback.side_effect = error("device unavailable")
    if operation == "configure":
        status = send(control, "config", seed=42)
    else:
        status = send(control, action="reset")
    assert status["result"] == "failed" and status["fault"] == "device unavailable"
    assert control.config == DEFAULTS and control.pending == {"friction_scale": 0.7}
    assert control.episode_id == 0 and not control.can_advance
    for action in ("resume", "step"):
        assert send(control, action=action)["result"] == "rejected"
        assert not control.can_advance
    callback.side_effect = None
    status = send(control, action="reset")
    assert status["fault"] is None and status["episode_id"] == 1
    assert control.config["friction_scale"] == 0.7
    assert send(control, action="resume")["state"] == "running"
