"""Offline checks of the standalone launcher and Lab 3.1 flight model."""

from contextlib import contextmanager
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rflyarm.launch.isaac import run_kit
from simulation.engine.scene import simulation_config


@pytest.mark.parametrize(
    ("viz", "sensors", "preview", "expected_rendering"),
    [("kit", True, False, True), ("none", False, False, False), ("none", False, True, True)],
)
def test_launch_uses_resolved_configuration_and_closes_on_error(
    monkeypatch, viz, sensors, preview, expected_rendering
):
    events = []
    app = object()
    cfg = SimpleNamespace()
    camera_args = "--/rtx/hydra/supportMultiTickRate=true"

    @contextmanager
    def launch_simulation(settings, options):
        assert settings is cfg
        assert options == {
            "visualizer": [viz],
            "enable_cameras": expected_rendering,
            "device": "cuda:0",
            "kit_args": camera_args,
        }
        settings.resolved = True
        events.append("launch")
        try:
            yield object()
        finally:
            events.append("close")

    def simulation_context(settings):
        assert settings is cfg and settings.resolved
        events.append("context")

    def runtime(running_app):
        assert running_app is app
        events.append("run")
        raise RuntimeError("failed scene")

    kit_app = SimpleNamespace(get_app=lambda: app)
    kit = SimpleNamespace(app=kit_app)
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(kit=kit))
    monkeypatch.setitem(sys.modules, "omni.kit", kit)
    monkeypatch.setitem(sys.modules, "omni.kit.app", kit_app)
    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(launch_simulation=launch_simulation))
    monkeypatch.setitem(sys.modules, "isaaclab.sim", SimpleNamespace(SimulationContext=simulation_context))
    monkeypatch.setattr("simulation.engine.scene.simulation_config", lambda device: cfg)
    monkeypatch.setenv("RFLYARM_AGENT_PREVIEW", "preview.jpg" if preview else "")
    with pytest.raises(RuntimeError, match="failed scene"):
        run_kit(runtime, visualizer=[viz], device="cuda:0", enable_cameras=sensors, kit_args=camera_args)
    assert events == ["launch", "context", "run", "close"]


@pytest.mark.parametrize("viz", ["kit", "none"])
def test_real_lab_scene_configuration(viz):
    pytest.importorskip("isaaclab")
    from isaaclab.app import validate_launch
    from isaaclab.utils import validate
    from isaaclab_isaacsim.physics import PhysxCfg
    from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg

    from simulation.world.scene_config import RflyarmSceneCfg

    cfg = simulation_config("cpu")
    options = {"visualizer": [viz]}
    _, kit_sources = validate_launch(cfg, options)
    assert kit_sources and isinstance(cfg.physics, PhysxCfg)
    assert options["kit_visualizer"] is (viz == "kit")
    assert not options["enable_cameras"]
    assert cfg.dt == 0.004 and cfg.render_interval == 5

    scene = RflyarmSceneCfg(num_envs=1, env_spacing=0.0)
    validate(scene)
    for camera in (scene.head_camera, scene.hand_camera):
        assert isinstance(camera.renderer_cfg, IsaacRtxRendererCfg)
        assert camera.data_types == ["rgb", "distance_to_image_plane"]
        assert (camera.width, camera.height) == (640, 480)
    assert {name: actuator.joint_effort_limit for name, actuator in scene.rflyarm.actuators.items()} == {
        "flight_only_joint_locks": 10000.0, "flight_arm": 500.0, "flight_gripper": 10000000.0,
    }


def test_real_lab_flight_model_cpu():
    pytest.importorskip("isaaclab")
    from simulation.robot.flight_controller import FlightController
    from simulation.robot.multirotor_dynamics import MultirotorDynamics

    robot = Mock(num_instances=1, device="cpu")
    robot.find_bodies.return_value = ([0], ["flight_base"])
    robot.data.body_link_pose_w = SimpleNamespace(torch=torch.tensor([[[0., 0., 1., 0., 0., 0., 1.]]]))
    robot.data.body_com_vel_w = SimpleNamespace(torch=torch.zeros(1, 1, 6))
    robot.data.body_mass = SimpleNamespace(torch=torch.tensor([[1., 2., 1.]]))
    flight = FlightController(robot, .004, (0., 0., 1., 0.))
    dynamics = MultirotorDynamics(robot, .004)
    wrench = flight.compute()
    torch.testing.assert_close(wrench, torch.tensor([[0., 0., 39.24, 0., 0., 0.]]))
    dynamics.apply_wrench(wrench)
    torch.testing.assert_close(dynamics.last_applied, torch.full((1, 6), 6.54))
    applied = robot.instantaneous_wrench_composer.add_forces_and_torques_index.call_args.kwargs
    assert applied["is_global"] is False and applied["body_ids"].tolist() == [0]
    torch.testing.assert_close(applied["forces"], wrench[:, None, :3])
    flight.set_velocity_target((.5, 0., 0.))
    assert flight.compute()[0, 4] > 0
    flight.set_velocity_target((0., 0., 0.), angular_velocity=(.1, 0., 0.))
    assert flight.compute()[0, 3] > 0
    assert flight.preserve_collective_thrust
