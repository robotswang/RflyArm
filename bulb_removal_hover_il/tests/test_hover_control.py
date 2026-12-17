from __future__ import annotations

import math

import pytest

from bulb_removal_hover_il.hover_control import (
    HOVER_ARM_COMMAND_SPEED_ENV,
    HOVER_ARM_PHYSICS_SPEED_ENV,
    hover_position_with_platform_offset,
    joint_step_for_rate,
    resolve_hover_arm_speed_config,
    validate_platform_offset,
)
from simulation.robot.arm_trajectory import cartesian_limits_for_arm_speed


def test_default_and_slow_pilot_speeds() -> None:
    default = resolve_hover_arm_speed_config(environment={})
    assert default.command_speed_rad_s == 1.0
    assert default.physics_speed_rad_s == pytest.approx(5.0)
    assert joint_step_for_rate(default.command_speed_rad_s, 50.0) == pytest.approx(0.02)

    slow = resolve_hover_arm_speed_config(
        environment={HOVER_ARM_COMMAND_SPEED_ENV: "0.3"}
    )
    assert slow.command_speed_rad_s == 0.3
    assert slow.physics_speed_rad_s == pytest.approx(0.36)
    assert joint_step_for_rate(slow.command_speed_rad_s, 50.0) == pytest.approx(0.006)


def test_physical_ceiling_must_exceed_command_cap() -> None:
    with pytest.raises(ValueError, match="must be greater"):
        resolve_hover_arm_speed_config(
            environment={
                HOVER_ARM_COMMAND_SPEED_ENV: "0.5",
                HOVER_ARM_PHYSICS_SPEED_ENV: "0.5",
            }
        )


def test_cartesian_acceleration_uses_squared_time_scale() -> None:
    full = cartesian_limits_for_arm_speed(1.0)
    half = cartesian_limits_for_arm_speed(0.5)
    assert half.max_linear_velocity_m_s == pytest.approx(
        full.max_linear_velocity_m_s * 0.5
    )
    assert half.max_angular_velocity_rad_s == pytest.approx(
        full.max_angular_velocity_rad_s * 0.5
    )
    assert half.max_linear_acceleration_m_s2 == pytest.approx(
        full.max_linear_acceleration_m_s2 * math.pow(0.5, 2)
    )
    assert half.max_angular_acceleration_rad_s2 == pytest.approx(
        full.max_angular_acceleration_rad_s2 * math.pow(0.5, 2)
    )


def test_platform_offset_contract_and_pose() -> None:
    assert validate_platform_offset(None, None) == (0.0, 0.0)
    assert validate_platform_offset(0.005, -0.010) == (0.005, -0.010)
    assert hover_position_with_platform_offset(0.001, -0.002) == pytest.approx(
        (0.061, -0.202, 7.701665)
    )
    with pytest.raises(ValueError, match="supplied together"):
        validate_platform_offset(0.001, None)
    with pytest.raises(ValueError, match="offset x"):
        validate_platform_offset(0.006, 0.0)
