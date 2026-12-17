"""Pure tests for the simulator visualizer selection contract."""

from __future__ import annotations

import os

from simulation import run_simulation


def test_visualizer_defaults_to_kit(monkeypatch) -> None:
    resolver = run_simulation._resolve_visualizer
    monkeypatch.delenv("RFLYARM_IL_VIZ", raising=False)

    assert resolver() == ["kit"]


def test_visualizer_none_is_explicitly_headless(monkeypatch) -> None:
    resolver = run_simulation._resolve_visualizer
    monkeypatch.setenv("RFLYARM_IL_VIZ", "none")

    assert resolver() == ["none"]


def test_explicit_viz_selection_is_used(monkeypatch) -> None:
    resolver = run_simulation._resolve_visualizer
    monkeypatch.setenv("RFLYARM_IL_VIZ", "kit")

    assert resolver() == ["kit"]


def test_invalid_visualizer_is_rejected(monkeypatch) -> None:
    resolver = run_simulation._resolve_visualizer
    monkeypatch.setenv("RFLYARM_IL_VIZ", "bogus")

    try:
        resolver()
    except RuntimeError as error:
        assert "RFLYARM_IL_VIZ" in str(error)
    else:  # pragma: no cover - defensive assertion for a contract test
        raise AssertionError("invalid visualizer mode was accepted")


def test_zero_argument_child_preserves_inherited_none(monkeypatch) -> None:
    configure = run_simulation._configure_visualizer_from_cli
    monkeypatch.setenv("RFLYARM_IL_VIZ", "none")

    assert configure([]) == "none"
    assert os.environ["RFLYARM_IL_VIZ"] == "none"


def test_explicit_cli_mode_overrides_inherited_selection(monkeypatch) -> None:
    configure = run_simulation._configure_visualizer_from_cli
    monkeypatch.setenv("RFLYARM_IL_VIZ", "none")

    assert configure(["--viz", "kit"]) == "kit"
    assert os.environ["RFLYARM_IL_VIZ"] == "kit"
