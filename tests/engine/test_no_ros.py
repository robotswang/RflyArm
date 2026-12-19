"""Optional offline simulation on a CPU without Kit, ROS or Torch."""

from contextlib import ExitStack
import os
import signal
import sys
from unittest.mock import MagicMock, Mock, patch

import pytest

from simulation import run_simulation
from simulation.engine import runtime as engine


@pytest.mark.parametrize("offline", [False, True])
def test_standard_launch_preserves_ros_by_default(monkeypatch, offline):
    monkeypatch.delenv(run_simulation.ISAAC_MARKER, raising=False)
    monkeypatch.delenv("RFLYARM_NO_ROS", raising=False)
    monkeypatch.setenv("RFLYARM_ENABLE_LIDAR", "1")
    monkeypatch.setenv("RFLYARM_ENABLE_CAMERAS", "0")
    monkeypatch.setattr(sys, "argv", ["sim", "--no-ros"] if offline else ["sim"])
    bootstrap = Mock(side_effect=lambda _: dict(os.environ))
    kit = Mock()
    monkeypatch.setattr(run_simulation, "bootstrap_isaac", bootstrap)
    monkeypatch.setattr(run_simulation, "run_kit", kit)
    with patch.dict(os.environ):
        run_simulation.main()
        assert (os.environ.get("RFLYARM_NO_ROS") == "1") is offline
        assert kit.call_args.kwargs["enable_cameras"] is not offline
        if offline:
            assert kit.call_args.kwargs["kit_args"] == ""


@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize("offline", [False, True])
def test_scene_runs_with_and_without_ros(monkeypatch, offline, platform):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("RFLYARM_NO_ROS", raising=False)
    if offline:
        monkeypatch.setenv("RFLYARM_NO_ROS", "1")
    bridge, lidar = Mock(), Mock()
    # A disabled launch must not even import the ROS or RTX writer modules.
    monkeypatch.setitem(sys.modules, "simulation.ros.bridge", None if offline else bridge)
    monkeypatch.setitem(sys.modules, "simulation.world.lidar_mount", None if offline else lidar)
    management = Mock()
    monkeypatch.setitem(sys.modules, "simulation.ros.management", None if offline else management)
    monkeypatch.setitem(sys.modules, "simulation.visualization.rotors", Mock())
    monkeypatch.setitem(sys.modules, "simulation.world.scene_config", Mock())
    for name in ("SceneMarkers", "Vehicle", "mount_cameras", "_describe"):
        monkeypatch.setattr(engine, name, Mock())

    app, sim, scene = Mock(), Mock(), MagicMock()
    app.is_running.side_effect = [True] * engine.RENDER_INTERVAL + [False]
    sim.get_physics_dt.return_value = 0.004
    profile = engine.RuntimeProfile(target_xyzyaw=(0.0, 0.0, 1.0, 0.0), lidar=True)
    events = Mock()
    events.attach_mock(lidar.FlightLidar.enable_extensions, "enable")
    load = Mock(wraps=engine._bridge_class)
    events.attach_mock(load, "load")
    monkeypatch.setattr(engine, "_bridge_class", load)
    engine.run_scene(app, sim, scene, Mock(), Mock(), profile)
    order = [call[0] for call in events.mock_calls]
    if offline:
        assert order == []
    else:
        assert order == (["enable", "load"] if platform == "win32" else ["load", "enable"])

    assert sim.step.call_count == engine.RENDER_INTERVAL
    assert engine.Vehicle.return_value.update.call_count == engine.RENDER_INTERVAL
    sim.render.assert_called_once()
    engine.mount_cameras.return_value.sync_for_render.assert_called_once()
    if not offline:
        ros = bridge.RflyarmRos2Bridge.return_value
        assert ros.process_commands.call_count == engine.RENDER_INTERVAL
        assert management.SimulationManager.return_value.publish.call_count == engine.RENDER_INTERVAL
        lidar.FlightLidar.return_value.close.assert_called_once()
        ros.shutdown.assert_called_once()


@pytest.mark.skipif(not hasattr(signal, "SIGBREAK"), reason="Windows console events only")
def test_windows_break_requests_clean_shutdown():
    previous = signal.getsignal(signal.SIGBREAK)
    with ExitStack() as resources:
        stopping = engine._stop_on_signal(resources)
        assert not stopping()
        signal.getsignal(signal.SIGBREAK)(signal.SIGBREAK, None)
        assert stopping()
    assert signal.getsignal(signal.SIGBREAK) is previous
