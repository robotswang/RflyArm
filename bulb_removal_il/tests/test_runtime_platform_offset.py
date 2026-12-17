"""Pure tests for the simulator's IL platform-offset contract."""

from __future__ import annotations

import pytest

from simulation import runtime


def _load_pose_resolver():
    return runtime._fixed_platform_pose_from_environment, vars(runtime)


def test_missing_offsets_preserve_exact_nominal_pose() -> None:
    resolve, namespace = _load_pose_resolver()

    pose = resolve({})

    assert pose is namespace["FIXED_PLATFORM_POSE_XYZW"]


@pytest.mark.parametrize(
    ("dx", "dy", "expected_xy"),
    [
        ("-0.005", "-0.010", (0.055, -0.210)),
        ("0", "0", (0.060, -0.200)),
        ("0.005", "-0.004", (0.065, -0.204)),
    ],
)
def test_valid_offsets_are_added_to_nominal_xy(dx, dy, expected_xy) -> None:
    resolve, _namespace = _load_pose_resolver()

    pose = resolve(
        {
            "RFLYARM_IL_PLATFORM_DX_M": dx,
            "RFLYARM_IL_PLATFORM_DY_M": dy,
        }
    )

    assert pose[:2] == pytest.approx(expected_xy)
    assert pose[2:] == (7.751665, 0.0, 0.0, 0.0, 1.0)


@pytest.mark.parametrize(
    "environment",
    [
        {"RFLYARM_IL_PLATFORM_DX_M": "0"},
        {"RFLYARM_IL_PLATFORM_DY_M": "0"},
    ],
)
def test_offsets_must_be_set_together(environment) -> None:
    resolve, _namespace = _load_pose_resolver()

    with pytest.raises(RuntimeError, match="must be set together"):
        resolve(environment)


@pytest.mark.parametrize("invalid", ["", "not-a-number", "nan", "inf", "-inf"])
@pytest.mark.parametrize(
    ("name", "other_name"),
    [
        ("RFLYARM_IL_PLATFORM_DX_M", "RFLYARM_IL_PLATFORM_DY_M"),
        ("RFLYARM_IL_PLATFORM_DY_M", "RFLYARM_IL_PLATFORM_DX_M"),
    ],
)
def test_offsets_must_be_finite_numbers(invalid, name, other_name) -> None:
    resolve, _namespace = _load_pose_resolver()
    environment = {name: invalid, other_name: "0"}

    with pytest.raises(RuntimeError, match=name):
        resolve(environment)


@pytest.mark.parametrize(
    ("dx", "dy", "invalid_name"),
    [
        ("-0.030001", "0", "RFLYARM_IL_PLATFORM_DX_M"),
        ("0.030001", "0", "RFLYARM_IL_PLATFORM_DX_M"),
        ("0", "-0.050001", "RFLYARM_IL_PLATFORM_DY_M"),
        ("0", "0.050001", "RFLYARM_IL_PLATFORM_DY_M"),
    ],
)
def test_offsets_outside_simulator_range_are_rejected(dx, dy, invalid_name) -> None:
    resolve, _namespace = _load_pose_resolver()

    with pytest.raises(RuntimeError, match=invalid_name):
        resolve(
            {
                "RFLYARM_IL_PLATFORM_DX_M": dx,
                "RFLYARM_IL_PLATFORM_DY_M": dy,
            }
        )
