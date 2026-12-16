"""Tests for the opt-in fixed-stroke completion marker."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


MODULE_NAME = "bulb_removal_il_fixed_remove_once_marker_test"
ROS_BOOTSTRAP_MARKER = "RFLYARM_IL_FIXED_REMOVE_ONCE_ROS_BOOTSTRAPPED"


def _load_entrypoint(monkeypatch):
    """Import the entrypoint without triggering its ROS re-exec."""

    monkeypatch.setenv(ROS_BOOTSTRAP_MARKER, "1")
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_fixed_remove_once.py"
    spec = importlib.util.spec_from_file_location(MODULE_NAME, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def _read_marker(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_completion_marker_is_opt_in(monkeypatch, tmp_path: Path) -> None:
    module = _load_entrypoint(monkeypatch)
    marker = tmp_path / "completion.json"
    monkeypatch.delenv(module.COMPLETION_MARKER_ENV, raising=False)

    module._write_completion_marker(status="success", exit_code=0)

    assert not marker.exists()


def test_success_marker_replaces_stale_file_atomically(monkeypatch, tmp_path: Path) -> None:
    module = _load_entrypoint(monkeypatch)
    marker = tmp_path / "nested" / "completion.json"
    monkeypatch.setenv(module.COMPLETION_MARKER_ENV, str(marker))
    marker.parent.mkdir()
    marker.write_text('{"status":"stale"}\n', encoding="utf-8")
    client = SimpleNamespace(
        final_rotation_rad=math.radians(35.5),
        final_rotation_sim_time_s=12.34,
    )

    module._write_completion_marker(
        status="success",
        exit_code=0,
        client=client,
    )

    payload = _read_marker(marker)
    assert payload["schema"] == module.COMPLETION_MARKER_SCHEMA
    assert payload["status"] == "success"
    assert payload["success"] is True
    assert payload["completed"] is True
    assert payload["exit_code"] == 0
    assert payload["final_rotation_rad"] == pytest.approx(math.radians(35.5))
    assert payload["final_rotation_deg"] == pytest.approx(35.5)
    assert payload["simulation_time_s"] == pytest.approx(12.34)
    assert payload["simulation_time_ns"] == 12_340_000_000
    assert payload["error"] is None
    assert list(marker.parent.glob(f".{marker.name}.*.tmp")) == []


def test_running_marker_invalidates_previous_result(monkeypatch, tmp_path: Path) -> None:
    module = _load_entrypoint(monkeypatch)
    marker = tmp_path / "completion.json"
    monkeypatch.setenv(module.COMPLETION_MARKER_ENV, str(marker))

    module._write_completion_marker(status="running", exit_code=1)

    payload = _read_marker(marker)
    assert payload["status"] == "running"
    assert payload["success"] is False
    assert payload["completed"] is False
    assert payload["final_rotation_rad"] is None


def test_failure_marker_contains_failure_status_and_error(monkeypatch, tmp_path: Path) -> None:
    module = _load_entrypoint(monkeypatch)
    marker = tmp_path / "completion.json"
    monkeypatch.setenv(module.COMPLETION_MARKER_ENV, str(marker))

    module._write_completion_marker(
        status="failure",
        exit_code=1,
        error=RuntimeError("rotation command timed out"),
    )

    payload = _read_marker(marker)
    assert payload["status"] == "failure"
    assert payload["success"] is False
    assert payload["completed"] is False
    assert payload["exit_code"] == 1
    assert payload["final_rotation_rad"] is None
    assert payload["error"] == "RuntimeError: rotation command timed out"


def test_marker_status_is_validated(monkeypatch, tmp_path: Path) -> None:
    module = _load_entrypoint(monkeypatch)
    monkeypatch.setenv(module.COMPLETION_MARKER_ENV, str(tmp_path / "completion.json"))

    with pytest.raises(ValueError, match="unsupported completion marker status"):
        module._write_completion_marker(status="done", exit_code=0)


def test_platform_offset_defaults_preserve_fixed_targets(monkeypatch) -> None:
    monkeypatch.delenv("RFLYARM_IL_PLATFORM_DX_M", raising=False)
    monkeypatch.delenv("RFLYARM_IL_PLATFORM_DY_M", raising=False)

    module = _load_entrypoint(monkeypatch)

    assert module.FIXED_PLATFORM_POSITION == (0.06, -0.2, 7.751665)
    assert module.PREGRASP_TARGET == module.PREGRASP_NOMINAL_TARGET
    assert module.GRASP_TARGET == module.GRASP_NOMINAL_TARGET
    assert module.ROTATION_START_TARGET == module.ROTATION_START_NOMINAL_TARGET
    assert module.ROTATION_END_TARGET == module.GRASP_NOMINAL_TARGET


def test_platform_offset_shifts_platform_and_compensates_all_tcp_targets(
    monkeypatch,
) -> None:
    monkeypatch.setenv("RFLYARM_IL_PLATFORM_DX_M", "0.005")
    monkeypatch.setenv("RFLYARM_IL_PLATFORM_DY_M", "-0.010")

    module = _load_entrypoint(monkeypatch)

    assert module.FIXED_PLATFORM_POSITION == pytest.approx(
        (0.065, -0.210, 7.751665)
    )
    assert module.PREGRASP_TARGET == pytest.approx((-0.005, 0.210, 0.55, 1.57, 1.57))
    assert module.GRASP_TARGET == pytest.approx((-0.005, 0.210, 0.563, 1.57, 1.57))
    assert module.ROTATION_START_TARGET == pytest.approx(
        (-0.005, 0.210, 0.563, 0.95, 1.57)
    )
    assert module.ROTATION_END_TARGET == pytest.approx(
        (-0.005, 0.210, 0.563, 1.57, 1.57)
    )
    assert module.ROTATION_POSITION == pytest.approx((-0.005, 0.210, 0.563))


def test_platform_offset_environment_requires_a_complete_pair(monkeypatch) -> None:
    module = _load_entrypoint(monkeypatch)
    monkeypatch.setenv(module.PLATFORM_DX_ENV, "0.0")
    monkeypatch.delenv(module.PLATFORM_DY_ENV, raising=False)

    with pytest.raises(RuntimeError, match="must be supplied together"):
        module._platform_offset_from_environment()


@pytest.mark.parametrize(
    ("dx", "dy"),
    [
        ("nan", "0.0"),
        ("0.005001", "0.0"),
        ("-0.005001", "0.0"),
        ("0.0", "0.000001"),
        ("0.0", "-0.010001"),
    ],
)
def test_platform_offset_environment_rejects_nonfinite_or_out_of_range_values(
    monkeypatch, dx: str, dy: str
) -> None:
    module = _load_entrypoint(monkeypatch)
    monkeypatch.setenv(module.PLATFORM_DX_ENV, dx)
    monkeypatch.setenv(module.PLATFORM_DY_ENV, dy)

    with pytest.raises(RuntimeError):
        module._platform_offset_from_environment()
