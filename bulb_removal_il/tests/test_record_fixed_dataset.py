"""Tests for the mandatory position-generalized collection launcher."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_launcher():
    path = Path(__file__).resolve().parents[1] / "scripts" / "record_fixed_dataset.py"
    spec = importlib.util.spec_from_file_location("bulb_removal_il_record_fixed_dataset", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_launcher_uses_remove_once_paths() -> None:
    module = _load_launcher()

    assert module.DEFAULT_DATASET_NAME == "rflyarm_bulb_remove_once"
    assert module._default_dataset_root().name == (
        "rflyarm_bulb_remove_once"
    )
    assert module._default_repo_id() == (
        "local/rflyarm_bulb_remove_once"
    )
    assert module._default_socket().name == (
        "lerobot_writer_rflyarm_bulb_remove_once.sock"
    )


def test_writer_command_targets_canonical_dataset() -> None:
    module = _load_launcher()

    command = module._build_writer_command()

    assert str(module._default_dataset_root()) in command
    assert module._default_repo_id() in command


def test_dataset_name_defaults_and_parses() -> None:
    module = _load_launcher()

    parser = module.build_parser()
    assert parser.parse_args([]).dataset_name == module.DEFAULT_DATASET_NAME
    assert parser.parse_args(
        ["--dataset-name", "rflyarm_bulb_remove_twice"]
    ).dataset_name == "rflyarm_bulb_remove_twice"


def test_dataset_name_derives_root_repo_and_socket_together() -> None:
    module = _load_launcher()
    name = "rflyarm_bulb_remove_once_v2"

    root = module._dataset_root_for(name)
    repo_id = module._repo_id_for(name)
    socket = module._socket_for(name)

    assert root == module._root() / "data" / "lerobot" / name
    assert repo_id == f"local/{name}"
    assert socket == module._root() / "cache" / f"lerobot_writer_{name}.sock"
    # A named dataset must not share the default dataset's socket, or two
    # collections could write frames into each other's writer.
    assert socket != module._default_socket()
    assert root != module._default_dataset_root()


def test_named_dataset_flows_into_writer_and_collector_commands() -> None:
    module = _load_launcher()
    name = "rflyarm_bulb_remove_dense"

    writer_command = module._build_writer_command(dataset_name=name)
    assert str(module._dataset_root_for(name)) in writer_command
    assert module._repo_id_for(name) in writer_command
    assert str(module._socket_for(name)) in writer_command

    collector_command = module._build_collector_command(
        completion_marker=Path("/tmp/marker.json"), dataset_name=name
    )
    assert str(module._socket_for(name)) in collector_command[2]


def test_dataset_name_rejects_unsafe_values() -> None:
    module = _load_launcher()

    for name in (
        "",
        "   ",
        "../escape",
        "nested/name",
        "-leading-dash",
        ".hidden",
        "has space",
        "semi;colon",
        "a" * (module.DATASET_NAME_MAX_LENGTH + 1),
    ):
        try:
            module._validate_dataset_name(name)
        except ValueError:
            continue
        raise AssertionError(f"unsafe dataset name was accepted: {name!r}")


def test_dataset_name_accepts_ordinary_names() -> None:
    module = _load_launcher()

    for name in (
        "rflyarm_bulb_remove_once",
        "rflyarm-bulb-remove-once",
        "run.2026-08-13",
        "v2",
        "A1",
    ):
        assert module._validate_dataset_name(name) == name


def test_named_dataset_reaches_spawned_processes(monkeypatch, tmp_path: Path) -> None:
    module = _load_launcher()
    name = "rflyarm_bulb_remove_named"
    calls = []

    def fake_popen(command, **kwargs):
        calls.append((command, kwargs))
        return object()

    waited = []
    monkeypatch.setattr(
        module, "_wait_for_socket", lambda path, **kwargs: waited.append(path)
    )
    monkeypatch.setattr(module.subprocess, "Popen", fake_popen)

    module._spawn_episode_processes(
        resume=False,
        env={"BASE": "kept"},
        completion_marker=tmp_path / "completion.json",
        platform_offset_xy_m=(0.0, -0.005),
        dataset_name=name,
    )

    assert waited == [module._socket_for(name)]
    assert str(module._dataset_root_for(name)) in calls[0][0]
    assert module._repo_id_for(name) in calls[0][0]
    assert str(module._socket_for(name)) in calls[1][0][2]


def test_committed_episode_count_uses_dataset_info(tmp_path: Path) -> None:
    module = _load_launcher()
    dataset_root = tmp_path / "dataset"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        '{"total_episodes": 3, "total_frames": 120}', encoding="utf-8"
    )

    assert module._committed_episode_count(dataset_root) == 3


def test_committed_episode_count_reads_info_json(tmp_path: Path) -> None:
    module = _load_launcher()
    dataset_root = tmp_path / "dataset"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        '{"total_episodes": 1}', encoding="utf-8"
    )
    assert module._committed_episode_count(dataset_root) == 1


def test_collector_command_uses_measured_only_backend() -> None:
    module = _load_launcher()
    marker = Path("/tmp/fixed-completion.json")
    command = module._build_collector_command(completion_marker=marker, episodes=1)

    assert command[:2] == ["/usr/bin/bash", "-lc"]
    shell_command = command[2]
    assert "record_dataset_node.py" in shell_command
    assert "--minimal" not in shell_command
    assert "--episodes 1" in shell_command
    assert str(module._default_socket()) in shell_command
    assert f"--completion-marker {marker}" in shell_command


def test_viz_parser_defaults_to_kit_and_accepts_none() -> None:
    module = _load_launcher()

    assert module.build_parser().parse_args([]).viz == "kit"
    assert module.build_parser().parse_args(["--viz", "none"]).viz == "none"


def test_platform_generalization_is_mandatory_and_reproducible() -> None:
    module = _load_launcher()

    parser = module.build_parser()
    parsed = parser.parse_args([])
    assert not hasattr(parsed, "generalize_platform")

    offsets = [module._platform_offset_for_episode(index) for index in range(20)]
    assert offsets == [module._platform_offset_for_episode(index) for index in range(20)]
    assert len(set(offsets)) == len(offsets)
    assert all(
        module.PLATFORM_DX_MIN_M <= dx <= module.PLATFORM_DX_MAX_M
        and module.PLATFORM_DY_MIN_M <= dy <= module.PLATFORM_DY_MAX_M
        for dx, dy in offsets
    )


def test_base_child_environment_removes_stale_internal_controls() -> None:
    module = _load_launcher()
    source = {
        "KEEP": "yes",
        module.PLATFORM_DX_ENV: "0.005",
        module.PLATFORM_DY_ENV: "-0.010",
        module.COMPLETION_MARKER_ENV: "/tmp/stale.json",
        module.VIZ_ENV: "none",
    }

    clean = module._base_child_environment(source)

    assert source[module.PLATFORM_DX_ENV] == "0.005"
    assert clean == {"KEEP": "yes"}


def test_simulation_command_is_zero_argument_fixed_entrypoint() -> None:
    module = _load_launcher()
    command = module._build_simulation_command()

    assert command == [
        "/usr/bin/python3",
        str(module._root() / "scripts" / "run_fixed_remove_once.py"),
    ]
    assert "--fixed-remove-once" not in command


def test_simulation_command_forwards_explicit_viz_mode() -> None:
    module = _load_launcher()

    command = module._build_simulation_command(viz="none")

    assert command == [
        "/usr/bin/python3",
        str(module._root() / "scripts" / "run_fixed_remove_once.py"),
        "--viz",
        "none",
    ]


def test_simulation_command_rejects_unknown_viz_mode() -> None:
    module = _load_launcher()

    try:
        module._build_simulation_command(viz="viewport")
    except ValueError as error:
        assert "invalid viz mode" in str(error)
    else:  # pragma: no cover - defensive assertion for a contract test
        raise AssertionError("unknown visualizer mode was accepted")


def test_simulation_environment_selects_offscreen_mode() -> None:
    module = _load_launcher()
    original = {"EXISTING": "kept"}

    offset = (-0.004, -0.006)
    simulation_env = module._build_simulation_environment(
        original,
        viz="none",
        platform_offset_xy_m=offset,
    )

    assert original == {"EXISTING": "kept"}
    assert simulation_env["EXISTING"] == "kept"
    assert simulation_env[module.VIZ_ENV] == "none"
    assert float(simulation_env[module.PLATFORM_DX_ENV]) == offset[0]
    assert float(simulation_env[module.PLATFORM_DY_ENV]) == offset[1]


def test_simulation_environment_can_explicitly_restore_kit() -> None:
    module = _load_launcher()
    original = {module.VIZ_ENV: "none", "EXISTING": "kept"}

    simulation_env = module._build_simulation_environment(
        original,
        viz="kit",
        platform_offset_xy_m=(0.005, 0.0),
    )

    assert original[module.VIZ_ENV] == "none"
    assert simulation_env[module.VIZ_ENV] == "kit"


def test_only_simulator_process_receives_viz_and_completion_environment(
    monkeypatch, tmp_path: Path
) -> None:
    module = _load_launcher()
    calls = []

    class Process:
        pass

    def fake_popen(command, **kwargs):
        calls.append((command, kwargs))
        return Process()

    monkeypatch.setattr(module, "_wait_for_socket", lambda *args, **kwargs: None)
    monkeypatch.setattr(module.subprocess, "Popen", fake_popen)

    marker = tmp_path / "completion.json"
    module._spawn_episode_processes(
        resume=False,
        env={"BASE": "kept"},
        completion_marker=marker,
        platform_offset_xy_m=(-0.002, -0.008),
    )

    assert len(calls) == 3
    assert calls[0][1]["env"]["BASE"] == calls[1][1]["env"]["BASE"] == "kept"
    simulator_command = calls[2][0]
    simulator_env = calls[2][1]["env"]
    assert f"--completion-marker {marker}" in calls[1][0][2]
    assert simulator_command[-2:] == ["--viz", "kit"]
    assert simulator_env == {
        "BASE": "kept",
        module.VIZ_ENV: "kit",
        module.COMPLETION_MARKER_ENV: str(marker),
        module.PLATFORM_DX_ENV: "-0.002",
        module.PLATFORM_DY_ENV: "-0.0080000000000000002",
    }


def test_simulation_environment_rejects_platform_offset_outside_contract() -> None:
    module = _load_launcher()

    for offset in (
        (-0.0051, -0.005),
        (0.0051, -0.005),
        (0.0, -0.0101),
        (0.0, 0.0001),
        (float("nan"), -0.005),
        (0.0, float("nan")),
    ):
        try:
            module._build_simulation_environment(
                {},
                platform_offset_xy_m=offset,
            )
        except ValueError as error:
            assert "platform d" in str(error)
        else:  # pragma: no cover - defensive assertion for a contract test
            raise AssertionError(f"out-of-range offset was accepted: {offset}")
