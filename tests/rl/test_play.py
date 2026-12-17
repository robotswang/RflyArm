"""Exercise both playback entry points without Kit, a checkpoint or a GPU."""

from contextlib import contextmanager
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from learning.rl_common import cli_args
from learning.rl_common.profiles import FIXED, HOVER
from rflyarm.core.assets import REPO_ROOT


@pytest.mark.parametrize("profile", [FIXED, HOVER], ids=["fixed", "hover"])
@pytest.mark.parametrize("outcome", ["video", "interrupt", "wrap_error", "load_error", "export_error"])
def test_playback_lifecycle(monkeypatch, profile, outcome):
    script = REPO_ROOT / profile.package / "scripts/rsl_rl/play.py"
    source = str(REPO_ROOT / profile.package / "source" / profile.package)
    monkeypatch.setattr(sys, "path", [path for path in sys.path if path != source])
    argv = [str(script), "--task", profile.gym_id, "--checkpoint", "model.pt", "--video", "--video_length", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    events = []

    def register(task):
        assert task == f"{profile.package}.tasks" and sys.path[0] == source
        events.append("register")
        if profile is HOVER:
            hook = Mock()
            hook.close.side_effect = lambda: events.append("rotors")
            monkeypatch.setitem(sys.modules, "_rotor_visualizer", Mock(install_rotor_visualization=lambda _: hook))
        else:
            base = "bulb_removal_rl.tasks.manager_based.bulb_removal_rl"
            for suffix in ("", ".bulb_removal_rl_env_cfg", ".mdp"):
                monkeypatch.setitem(sys.modules, base + suffix, Mock())

    @contextmanager
    def launch(*_):
        try:
            yield
        finally:
            events.append("shutdown")

    monkeypatch.setattr("learning.rl_common.profiles.import_module", register)
    raw, wrapped, runner = Mock(), Mock(), Mock()
    wrapped.unwrapped.step_dt = 0.02
    wrapped.step.return_value = (None, 0, False, {})
    backend = Mock(wrap_rsl_rl_env=Mock(return_value=wrapped), create_rsl_rl_runner=Mock(return_value=runner))
    helpers = Mock()
    helpers.close_env.side_effect = lambda env: events.append("wrapped" if env is wrapped else "raw")
    cfg = SimpleNamespace(sim=SimpleNamespace(device="cpu"))
    agent = SimpleNamespace(experiment_name="test", seed=42, logger="tensorboard")
    for name, module in {
        "cli_args": cli_args,
        "gymnasium": Mock(make=Mock(return_value=raw)),
        "isaaclab.app": Mock(
            launch_simulation=launch, add_launcher_args=lambda parser: parser.set_defaults(deterministic=False)
        ),
        "isaaclab.envs": SimpleNamespace(ManagerBasedRLEnvCfg=object, DirectRLEnvCfg=object, DirectMARLEnvCfg=object),
        "isaaclab.managers": Mock(),
        "isaaclab.utils.assets": Mock(retrieve_file_path=lambda path: path),
        "isaaclab.utils.math": Mock(),
        "isaaclab.utils.seed": Mock(),
        "isaaclab.utils.string": Mock(list_intersection=lambda left, right: left),
        "isaaclab_rl.entrypoints.backends.runner_rsl_rl": backend,
        "isaaclab_rl.entrypoints.common": helpers,
        "isaaclab_rl.rsl_rl": Mock(),
        "isaaclab_tasks.utils": Mock(
            resolve_task_config=lambda *args, **kwargs: (cfg, agent),
            setup_preset_cli=lambda parser: parser.parse_known_args(),
        ),
        "isaaclab_tasks_experimental": None,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    if outcome == "interrupt":
        wrapped.step.side_effect = KeyboardInterrupt
    if outcome.endswith("_error"):
        operation = {
            "wrap_error": backend.wrap_rsl_rl_env,
            "load_error": runner.load,
            "export_error": runner.export_policy_to_onnx,
        }[outcome]
        operation.side_effect = RuntimeError(outcome)
        with pytest.raises(RuntimeError, match=outcome):
            runpy.run_path(str(script), run_name="__main__")
    else:
        runpy.run_path(str(script), run_name="__main__")
        assert wrapped.step.call_count == (2 if outcome == "video" else 1)

    video = helpers.apply_video_recording.call_args.args[2]
    assert video.video == "viz:kit" and video.video_length == 2
    assert events == [
        "register",
        *(["rotors"] if profile is HOVER else []),
        "raw" if outcome == "wrap_error" else "wrapped",
        "shutdown",
    ]
