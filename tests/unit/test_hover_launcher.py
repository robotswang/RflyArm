"""Exercise the airborne launcher with the Isaac application boundary mocked."""

import json
import math
import os
from unittest.mock import Mock, patch

import pytest

from simulation.hover import control, launcher, runtime
from simulation.robot.arm_trajectory import cartesian_limits_for_arm_speed


@pytest.fixture(autouse=True)
def clean_launch_environment():
    with patch.dict(os.environ):
        for name in tuple(os.environ):
            if name.startswith("RFLYARM_"):
                del os.environ[name]
        yield


def test_headless_offline_launch_reaches_shared_runtime(monkeypatch):
    calls = []
    run_scene = Mock()
    monkeypatch.setattr(runtime, "launch", run_scene)
    monkeypatch.setattr(launcher, "bootstrap_isaac", lambda _: calls.append(dict(os.environ)))
    simulated_app = object()

    def fake_kit(callback, **kwargs):
        assert kwargs == {"visualizer": ["none"], "device": launcher.DEVICE, "enable_cameras": True}
        callback(simulated_app)

    monkeypatch.setattr(launcher, "run_kit", fake_kit)
    launcher.main([
        "--viz", "none", "--no-ros", "--platform-offset-m", "0.005", "-0.010",
        "--arm-speed-rad-s", "0.5", "--arm-physics-speed-rad-s", "0.8",
    ])
    (environment,) = calls
    assert environment["RFLYARM_NO_ROS"] == "1"
    assert environment["RFLYARM_VIZ"] == "none"
    assert float(environment["RFLYARM_PLATFORM_DX_M"]) == 0.005
    assert float(environment["RFLYARM_PLATFORM_DY_M"]) == -0.010
    app, profile = run_scene.call_args.args
    assert app is simulated_app
    assert profile.target_xyzyaw == pytest.approx((0.065, -0.210, 7.701665, 0.0))
    assert profile.arm_command_speed_rad_s == 0.5
    assert profile.arm_physics_speed_rad_s == 0.8

    # The bootstrap restarts this same file without the original arguments.
    os.environ[launcher.ISAAC_MARKER] = "1"
    launcher.main([])
    assert run_scene.call_args.args == (simulated_app, profile)


def test_ros_enabled_by_default_and_split_offsets():
    assert launcher._configure_visualizer_from_cli([
        "--platform-offset-x-m", "-0.004", "--platform-offset-y-m", "-0.003",
    ]) == "kit"
    assert "RFLYARM_NO_ROS" not in os.environ
    assert control.read_airborne_pose() == pytest.approx((0.056, -0.203, 7.701665, 0, 0, 0, 1))
    assert control.resolve_hover_arm_speed_config() == control.HoverArmSpeedConfig(1.0, 5.0)


def test_inherited_pose_is_normalized_and_sets_yaw():
    os.environ["RFLYARM_VIZ"] = "none"
    os.environ[control.HOVER_ARM_COMMAND_SPEED_ENV] = "0.3"
    os.environ[control.INITIAL_AIRBORNE_POSE_ENV] = json.dumps({
        "position": {"x": 0.06, "y": -0.2, "z": 7.7},
        "orientation": {"x": 0, "y": 0, "z": 2, "w": 2},
    })
    assert launcher._configure_visualizer_from_cli([]) == "none"
    profile = runtime._profile(control.read_airborne_pose())
    assert math.hypot(*profile.initial_pose[3:]) == pytest.approx(1.0)
    assert profile.target_xyzyaw == pytest.approx((0.06, -0.2, 7.7, math.pi / 2))
    assert profile.arm_physics_speed_rad_s == pytest.approx(0.36)


@pytest.mark.parametrize("arguments", [
    "--arm-speed-rad-s 0.4",
    "--arm-speed-rad-s 0.5 --arm-physics-speed-rad-s 0.5",
    "--arm-physics-speed-rad-s 5.01",
    "--arm-physics-speed-rad-s nan",
    "--platform-offset-x-m 0.001",
    "--platform-offset-m 0.006 0",
    "--platform-offset-m 0 0.001",
    "--platform-offset-m 0 nan",
    "--platform-offset-m 0 0 --platform-offset-y-m 0",
])
def test_invalid_options_fail_before_bootstrap(arguments):
    with pytest.raises(SystemExit) as error:
        launcher._configure_visualizer_from_cli(arguments.split())
    assert error.value.code == 2


def test_cartesian_acceleration_uses_squared_time_scale():
    full = cartesian_limits_for_arm_speed(1.0)
    half = cartesian_limits_for_arm_speed(0.5)
    assert half.max_linear_velocity_m_s == pytest.approx(full.max_linear_velocity_m_s * 0.5)
    assert half.max_angular_velocity_rad_s == pytest.approx(full.max_angular_velocity_rad_s * 0.5)
    assert half.max_linear_acceleration_m_s2 == pytest.approx(full.max_linear_acceleration_m_s2 * 0.25)
    assert half.max_angular_acceleration_rad_s2 == pytest.approx(full.max_angular_acceleration_rad_s2 * 0.25)
