"""Verify the native lidar writer contract without starting Kit or a ROS graph."""

import sys
from unittest.mock import MagicMock, Mock, call

from simulation.world.lidar_mount import FlightLidar


def test_lidar_only_explicitly_renders_and_publishes_on_the_original_topic(monkeypatch):
    # Both ROS RGB-D cameras and the viewport can be off during a lidar run.
    rtx, sensors, timeline = Mock(), Mock(), Mock()
    app, omni = Mock(), Mock()
    omni.timeline.get_timeline_interface.return_value = timeline
    timeline.is_playing.return_value = True
    for name, module in {
        "isaacsim.sensors.experimental.rtx": sensors,
        "isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils": rtx,
        "pxr": MagicMock(),
        "omni": omni,
        "omni.timeline": omni.timeline,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("simulation.world.lidar_mount.read_body_pose", lambda *_: (0, 0, 0, 0, 0, 0, 1))

    FlightLidar.enable_extensions(app)
    lidar = FlightLidar(app, Mock(), Mock(), 0)
    assert app.get_extension_manager().set_extension_enabled_immediate.call_args_list == [
        call("isaacsim.sensors.experimental.rtx", True),
        call("isaacsim.ros2.bridge", True),
    ]
    rtx.ensure_rtx_hydra_engine_attached.assert_called_once_with()
    assert timeline.method_calls == [call.is_playing(), call.pause(), call.play()]
    sensors.Lidar.create.assert_called_once_with(
        path="/World/RflyarmLidar/Sensor", config="Example_Rotary", tick_rate=10.0
    )
    sensor = sensors.LidarSensor.return_value
    sensor.attach_writer.assert_called_once_with(
        "RtxLidarROS2PublishPointCloud",
        topicName="/lidar/points",
        frameId="lidar_link",
        context=0,
        queueSize=1,
    )
    lidar.ensure_render_update()
    rtx.ensure_isaac_rtx_render_update.assert_called_once_with(force=True)
    lidar.close()
    sensor.detach_writer.assert_called_once_with("RtxLidarROS2PublishPointCloud")
