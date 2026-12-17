"""CPU checks for the shared scene lifecycle, with no Isaac app or ROS graph."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from simulation import runtime
from simulation.engine import runtime as engine
from simulation.engine.loop import run_loop
from simulation.engine.scene import reset_joints, reset_root
from simulation.engine.vehicle import Vehicle, joint_hold
from simulation.ros.lidar_tf import rtx_timestamp_ns
from simulation.sensors.cameras import CameraRig


def test_fixed_pose_and_sensor_switches(monkeypatch):
    monkeypatch.setenv("RFLYARM_ENABLE_LIDAR", "0")
    monkeypatch.setenv("RFLYARM_ENABLE_CAMERAS", "0")
    monkeypatch.setenv(runtime.FIXED_PLATFORM_ENV, "1")
    monkeypatch.setenv(runtime.IL_PLATFORM_DX_ENV, "0.03")
    monkeypatch.setenv(runtime.IL_PLATFORM_DY_ENV, "-0.05")
    launch = Mock()
    monkeypatch.setattr(runtime, "launch", launch)
    runtime.main(None)
    profile = launch.call_args.args[1]
    assert not profile.airborne and not profile.cameras and not profile.lidar
    assert profile.initial_pose == pytest.approx((0.09, -0.25, 7.751665, 0, 0, 0, 1))
    assert profile.target_xyzyaw == (0.0, 0.0, 1.0, 0.0)
    assert profile.synchronized_state_queue_depth is None
    assert profile.camera_queue_depth is None
    assert profile.camera_reliability is None


def test_hover_profile_is_independent_of_normal_sensor_flags(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "bulb_removal_hover_il/src"))
    monkeypatch.setenv("RFLYARM_ENABLE_LIDAR", "1")
    monkeypatch.setenv("RFLYARM_ENABLE_CAMERAS", "0")
    from bulb_removal_hover_il import hover_runtime as hover

    profile = hover._profile(hover_arm_speed=hover.HoverArmSpeedConfig(0.5, 0.6))
    assert profile.airborne and profile.cameras and not profile.lidar
    assert not profile.camera_markers and profile.force_camera_update
    assert profile.initial_pose == (0.06, -0.2, 7.701665, 0.0, 0.0, 0.0, 1.0)
    assert profile.target_xyzyaw == (0.06, -0.2, 7.701665, 0.0)
    assert profile.camera_queue_depth == 1
    assert profile.synchronized_state_queue_depth == 1
    assert profile.camera_reliability == "reliable"
    assert profile.arm_command_speed_rad_s == 0.5 and profile.arm_physics_speed_rad_s == 0.6
    assert profile.flight_tuning.max_yaw_torque == 1.0


def test_physics_render_and_publication_order():
    app, calls = Mock(), Mock()
    app.is_running.side_effect = [True] * 10 + [False]
    pose = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]
    calls.rotors.sync_to_usd.return_value = pose
    run_loop(
        app,
        calls.sim,
        calls.scene,
        dt=0.004,
        vehicle=calls.vehicle,
        ros=calls.ros,
        cameras=calls.cameras,
        markers=calls.markers,
        rotors=calls.rotors,
        lidar=calls.lidar,
        lidar_tf=calls.tf,
    )
    expected = []
    for index in range(1, 11):
        expected.extend(
            [
                call.ros.process_commands(),
                call.ros.process_task_commands(),
                call.ros.update_arm_trajectory(0.004),
                call.vehicle.update(0.004),
                call.scene.write_data_to_sim(),
                call.rotors.advance(calls.vehicle.dynamics.last_applied, 0.004),
                call.sim.step(render=False),
                call.scene.update(0.004),
            ]
        )
        if index % 5 == 0:
            expected.extend(
                [
                    call.cameras.sync_for_render(),
                    call.markers.update_ceiling(calls.scene),
                    call.markers.update_arm(calls.vehicle),
                    call.rotors.sync_to_usd(),
                    call.lidar.sync_to_usd(pose),
                    call.sim.render(),
                    call.lidar.ensure_render_update(),
                ]
            )
        expected.append(call.ros.publish_states(sim_time_ns=index * 4_000_000, dt=0.004))
        if index % 5 == 0:
            expected.append(call.tf.publish(pose))
    assert calls.mock_calls == expected


def test_camera_mounts_are_updated_before_sampling():
    operations = Mock()
    rig = CameraRig(SimpleNamespace(device="cpu"), operations.pose, force_update=True)
    for i, name in enumerate(("hand_camera", "head_camera")):
        camera = getattr(operations, name)
        camera.cfg.offset = SimpleNamespace(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0))
        rig.attach(name, camera, i)
    operations.reset_mock()
    rig.sync_for_render()
    assert [entry[0] for entry in operations.mock_calls] == [
        "pose",
        "pose",
        "hand_camera.update",
        "head_camera.update",
    ]
    assert [s["topic_prefix"] for s in rig.streams] == ["/hand_camera", "/head_camera"]
    operations.hand_camera.update.assert_called_once_with(0.0, force_recompute=True)
    rig.force_update = False
    operations.reset_mock()
    rig.sync_for_render()
    assert [entry[0] for entry in operations.mock_calls] == ["pose", "pose"]


def test_actuator_reset_and_passive_joint_exclusion():
    robot = Mock(device="cpu", num_instances=1, num_joints=6)
    robot.data.default_joint_pos = torch.ones(1, 6)
    robot.data.default_joint_vel = torch.zeros(1, 6)
    reset_joints(robot)
    pos = robot.write_joint_state_to_sim_mask.call_args.kwargs["position"]
    assert torch.equal(pos, robot.data.default_joint_pos) and pos is not robot.data.default_joint_pos
    reset_root(robot, (0.06, -0.2, 7.701665, 0.0, 0.0, 0.0, 1.0))
    assert robot.write_root_pose_to_sim_index.call_args.kwargs["root_pose"].shape == (1, 7)
    assert not robot.write_root_velocity_to_sim_index.call_args.kwargs["root_velocity"].any()
    ids, target = joint_hold(
        robot,
        Mock(joint_ids=torch.tensor([0, 1]), follower_joint_ids=torch.tensor([2, 3])),
        Mock(joint_ids=torch.tensor([5])),
    )
    assert ids.tolist() == [4] and target.tolist() == [[0.0]]


def test_takeoff_is_idempotent():
    vehicle = Vehicle.__new__(Vehicle)
    vehicle.flight = Mock()
    vehicle.target = (0.0, 0.0, 1.0, 0.0)
    vehicle.active = False
    assert vehicle.request_takeoff()
    assert not vehicle.request_takeoff()
    assert vehicle.flight.mock_calls == [
        call.unlock_platform(),
        call.set_target((0.0, 0.0, 1.0), yaw=0.0),
    ]


def test_lidar_timestamp_uses_rtx_warmup_time():
    stage = Mock()
    clock = stage.GetPrimAtPath.return_value
    clock.GetAttribute.return_value.Get.return_value = 1.024
    assert rtx_timestamp_ns(stage) == 1_024_000_000
    clock.HasAttribute.return_value = False
    with pytest.raises(RuntimeError, match="clock"):
        rtx_timestamp_ns(stage)


def test_lidar_tf_setup_failure_detaches_writer_then_shuts_down_ros(monkeypatch):
    events = Mock()
    monkeypatch.setitem(sys.modules, "simulation.ros.bridge", Mock(RflyarmRos2Bridge=events.bridge))
    monkeypatch.setitem(sys.modules, "simulation.visualization.rotors", Mock())
    monkeypatch.setitem(sys.modules, "simulation.world.scene_config", Mock())
    monkeypatch.setitem(
        sys.modules,
        "simulation.world.lidar_mount",
        Mock(
            FlightLidar=events.lidar,
            LidarTransforms=Mock(side_effect=RuntimeError("TF setup")),
        ),
    )
    for name in ("SceneMarkers", "Vehicle", "mount_cameras", "_describe"):
        monkeypatch.setattr(engine, name, Mock())
    profile = engine.RuntimeProfile(target_xyzyaw=(0.0, 0.0, 1.0, 0.0), lidar=True)
    with pytest.raises(RuntimeError, match="TF setup"):
        engine.run_scene(Mock(), Mock(), {"rflyarm": Mock()}, Mock(), Mock(), profile)
    assert events.mock_calls[-2:] == [call.lidar().close(), call.bridge().shutdown()]


def test_stop_requests_finish_the_current_step_and_restore_handlers():
    from contextlib import ExitStack
    import signal

    from simulation.engine.runtime import _stop_on_signal

    original = signal.getsignal(signal.SIGTERM)
    with ExitStack() as resources:
        stopping = _stop_on_signal(resources)
        assert not stopping()
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert stopping()
    assert signal.getsignal(signal.SIGTERM) is original
