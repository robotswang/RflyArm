"""RTX rotary lidar on the upper flight plate, synchronized from PhysX/Fabric."""

from __future__ import annotations

from pxr import Gf, UsdGeom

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

    def __init__(self, app, stage, robot, body_id):
        import isaacsim.core.experimental.utils.app as app_utils

        app_utils.enable_extension("isaacsim.sensors.experimental.rtx")
        app_utils.enable_extension("isaacsim.ros2.bridge")
        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_rtx_hydra_engine_attached

        ensure_rtx_hydra_engine_attached()
        app.update()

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
            schemas=["OmniSensorAPI"],
        )
        self.sensor = LidarSensor(self.lidar, annotators=[])
        # The native global context reads ROS_DOMAIN_ID like the rclpy bridge.
        self.ros_context = 0
        self.sensor.attach_writer(
            POINT_CLOUD_WRITER,
            topicName=LIDAR_TOPIC,
            frameId=LIDAR_FRAME,
            context=self.ros_context,
        )

    def sync_to_usd(self, pose=None):
        if pose is None:
            pose = read_body_pose(self.robot, self.body_id)
        x, y, z, qx, qy, qz, qw = pose
        body = Gf.Matrix4d(1)
        body.SetRotate(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)).GetNormalized())
        body.SetTranslateOnly(Gf.Vec3d(x, y, z))
        self.pose_op.Set(self.mount * body)

    def close(self):
        self.sensor.detach_writer(POINT_CLOUD_WRITER)

    def ensure_render_update(self):
        # With --viz none, explicitly flush Fabric and render without advancing physics.
        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update

        ensure_isaac_rtx_render_update()


__all__ = ["FlightLidar", "LidarTransforms"]
