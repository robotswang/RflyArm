"""Map to flight base to lidar transforms aligned with the native RTX writer."""

from __future__ import annotations

from simulation.ros.contract import DEFAULT_PUBLISH_CONFIG, FRAMES
from simulation.sensors.lidar import LIDAR_FRAME, LIDAR_OFFSET_M, read_body_pose


def rtx_timestamp_ns(fabric_stage) -> int:
    """Use the writer's PhysX time, including reset warmup before step zero."""

    clock = fabric_stage.GetPrimAtPath("/ExternalSimulationTime")
    if not clock or not clock.HasAttribute("omni:time"):
        raise RuntimeError("RTX renderer simulation clock is unavailable")
    return round(float(clock.GetAttribute("omni:time").Get()) * 1e9)


class LidarTransforms:
    def __init__(self, node, robot, body_id):
        import omni.usd
        import usdrt
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import TransformStamped
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from tf2_msgs.msg import TFMessage

        self.fabric_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
        self.robot, self.body_id = robot, body_id
        self.Time, self.TFMessage, self.TransformStamped = Time, TFMessage, TransformStamped
        self.dynamic = node.create_publisher(
            TFMessage, "/tf", DEFAULT_PUBLISH_CONFIG.state_queue_depth
        )
        self.static = node.create_publisher(
            TFMessage,
            "/tf_static",
            QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        message = TransformStamped()
        message.header.frame_id = FRAMES.flight_base
        message.child_frame_id = LIDAR_FRAME
        offset = message.transform.translation
        offset.x, offset.y, offset.z = LIDAR_OFFSET_M
        message.transform.rotation.w = 1.0
        self.static.publish(TFMessage(transforms=[message]))

    def publish(self, pose=None) -> None:
        sec, nanosec = divmod(rtx_timestamp_ns(self.fabric_stage), 10**9)
        if pose is None:
            pose = read_body_pose(self.robot, self.body_id)
        message = self.TransformStamped()
        message.header.stamp = self.Time(sec=sec, nanosec=nanosec)
        message.header.frame_id = FRAMES.map
        message.child_frame_id = FRAMES.flight_base
        p = message.transform.translation
        q = message.transform.rotation
        p.x, p.y, p.z, q.x, q.y, q.z, q.w = pose
        self.dynamic.publish(self.TFMessage(transforms=[message]))
