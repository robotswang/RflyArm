"""RTX rotary lidar on the upper flight plate, synchronized from PhysX/Fabric."""

from __future__ import annotations

from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG
from simulation.ros.lidar_tf import LidarTransforms  # Compatibility export.
from simulation.sensors.lidar import (
    LIDAR_FRAME,
    LIDAR_HZ,
    LIDAR_OFFSET_M,
    LIDAR_TOPIC,
    read_body_pose,
)

LIDAR_ROOT = "/World/RflyarmLidar"
POINT_CLOUD_WRITER = "RtxLidarROS2PublishPointCloud"


class FlightLidar:
    """One massless RTX sensor and visual housing."""

    @staticmethod
    def enable_extensions(app):
        # Lab's minimal Kit experience does not preload Isaac Sim's app helpers.
        extensions = app.get_extension_manager()
        for name in ("isaacsim.sensors.experimental.rtx", "isaacsim.ros2.bridge"):
            if not extensions.set_extension_enabled_immediate(name, True):
                raise RuntimeError(f"Failed to enable Kit extension {name}")

    def __init__(self, app, stage, robot, body_id):
        from isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils import (
            ensure_isaac_rtx_render_update,
            ensure_rtx_hydra_engine_attached,
        )
        from pxr import Gf, UsdGeom

        ensure_rtx_hydra_engine_attached()
        app.update()

        self.pump = ensure_isaac_rtx_render_update
        self.gf = Gf
        self.robot, self.body_id = robot, body_id
        root = UsdGeom.Xform.Define(stage, LIDAR_ROOT)
        root.SetResetXformStack(True)
        self.pose_op = root.AddTransformOp()
        self.mount = Gf.Matrix4d(1)
        self.mount.SetTranslate(Gf.Vec3d(*LIDAR_OFFSET_M))
        # Leave the optical band around z=0 unobstructed.
        for name, radius, height, z, color in (
            ("Housing", 0.022, 0.022, -0.019, (0.06, 0.07, 0.08)),
            ("Cap", 0.023, 0.006, 0.011, (1.0, 0.32, 0.04)),
            ("Foot", 0.026, 0.006, -0.027, (0.22, 0.24, 0.26)),
        ):
            shape = UsdGeom.Cylinder.Define(stage, f"{LIDAR_ROOT}/{name}")
            shape.CreateRadiusAttr(radius)
            shape.CreateHeightAttr(height)
            shape.CreateAxisAttr("Z")
            shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            shape.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
        self.sync_to_usd()
        # PhysX is already playing after reset. Attach before a PLAY transition.
        import omni.timeline

        timeline = omni.timeline.get_timeline_interface()
        resume = timeline.is_playing()
        if resume:
            timeline.pause()
        try:
            self._create_pipeline()
        finally:
            if resume:
                timeline.play()
        print(
            f"[Rflyarm] RTX lidar: {LIDAR_TOPIC} PointCloud2, frame={LIDAR_FRAME}, "
            f"{LIDAR_HZ:g} Hz, body offset={LIDAR_OFFSET_M}, native ROS context={self.ros_context}"
        )

    def _create_pipeline(self):
        from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

        self.lidar = Lidar.create(
            path=LIDAR_ROOT + "/Sensor",
            config="Example_Rotary",
            tick_rate=LIDAR_HZ,
        )
        self.sensor = LidarSensor(self.lidar, annotators=[])
        # The native global context reads ROS_DOMAIN_ID like the rclpy bridge.
        self.ros_context = 0
        self.sensor.attach_writer(
            POINT_CLOUD_WRITER,
            topicName=LIDAR_TOPIC,
            frameId=LIDAR_FRAME,
            context=self.ros_context,
            queueSize=DEFAULT_PUBLISH_CONFIG.state_queue_depth,
        )

    def sync_to_usd(self, pose=None):
        if pose is None:
            pose = read_body_pose(self.robot, self.body_id)
        x, y, z, qx, qy, qz, qw = pose
        body = self.gf.Matrix4d(1)
        body.SetRotate(self.gf.Quatd(qw, self.gf.Vec3d(qx, qy, qz)).GetNormalized())
        body.SetTranslateOnly(self.gf.Vec3d(x, y, z))
        self.pose_op.Set(self.mount * body)

    def close(self):
        self.sensor.detach_writer(POINT_CLOUD_WRITER)

    def ensure_render_update(self):
        # Native RTX lidar is outside Lab's camera registry. Keep the writer
        # running even when there is no viewport or other camera sensor.
        self.pump(force=True)


__all__ = ["FlightLidar", "LidarTransforms"]
