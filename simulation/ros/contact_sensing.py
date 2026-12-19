"""PhysX wrist reaction and instantaneous contact reports for the ROS bridge."""

from __future__ import annotations

import json
import math

from simulation.ros.contract import FRAMES, TOPICS
from simulation.world.ceiling_bulb import CEILING_BULB_PATH, CEILING_SOCKET_PATH


def enable_contact_reports(stage) -> None:
    """Enable per-step reports on the runtime layer before PhysX parses the scene."""

    from isaaclab.app.settings_manager import get_settings_manager
    from pxr import PhysxSchema, Usd, UsdPhysics

    from simulation.world.scene_config import RFLYARM_PRIM_PATH

    # PhysxManager disables reports by default. Use the same opt-in as
    # Isaac Lab's ContactSensor without changing the GPU pipeline.
    get_settings_manager().set("/physics/disableContactProcessing", False)
    for path in (RFLYARM_PRIM_PATH, CEILING_BULB_PATH, CEILING_SOCKET_PATH):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)


def _point_velocity(position, twist, point):
    """World velocity of the point, including rotation about the body's COM."""

    x, y, z = (p - c for p, c in zip(point, position))
    u, v, w, a, b, c = twist
    return (u + b * z - c * y, v + c * x - a * z, w + a * y - b * x)


def _slip_speed(v0, v1, normal):
    """Magnitude of relative tangential velocity in m/s, or unknown."""

    if v0 is None or v1 is None:
        return None
    delta = [a - b for a, b in zip(v0, v1)]
    projection = sum(v * n for v, n in zip(delta, normal))
    return math.hypot(*(v - projection * n for v, n in zip(delta, normal)))


def _contact_points(sensors, counts, starts, forces, positions, normals, gaps, others, velocity_at):
    """Resolve the PhysX sensor ranges and count each pair once."""

    reported = set()
    points = []
    for sensor, count, start in zip(sensors, counts, starts):
        for index in range(start, start + count):
            other = others[index]
            if (other, sensor) in reported:
                continue
            reported.add((sensor, other))
            point = positions[index]
            normal = normals[index]
            force = forces[index][0]
            points.append({
                "actors": [sensor, other],
                "position_m": point,
                "normal": normal,
                "force_n": [force * n for n in normal],
                "normal_force_n": abs(force),
                "slip_m_s": _slip_speed(
                    velocity_at(sensor, point), velocity_at(other, point), normal
                ),
                "separation_m": gaps[index][0],
            })
    return points


class ContactSensing:
    """Sample the active physics step, never the command targets or previous episode."""

    def __init__(self, node, scene, vehicle, dt):
        from geometry_msgs.msg import WrenchStamped
        from isaaclab.sim import SimulationContext
        from pxr import Usd, UsdPhysics
        from std_msgs.msg import String

        from simulation.world.scene_config import RFLYARM_PRIM_PATH

        self._dt = dt
        sim = SimulationContext.instance()
        paths = [
            str(prim.GetPath())
            for prim in Usd.PrimRange(sim.stage.GetPrimAtPath(RFLYARM_PRIM_PATH))
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        paths.extend((CEILING_BULB_PATH, CEILING_SOCKET_PATH))
        self._view = sim.physics_sim_view.create_rigid_contact_view(
            paths, max_contact_data_count=32 * len(paths)
        )
        self._sensors = self._view.sensor_paths
        if not self._sensors:
            raise RuntimeError("PhysX contact view did not match any rigid bodies")
        self._wrench_type = WrenchStamped
        self._string_type = String
        self._wrench = node.create_publisher(WrenchStamped, TOPICS.gripper_wrench, 10)
        self._contacts = node.create_publisher(String, TOPICS.contact_states, 10)
        self._robot_path = RFLYARM_PRIM_PATH + "/"
        self.reset(vehicle)
        self._objects = {
            CEILING_SOCKET_PATH: scene["ceiling_socket"],
            CEILING_BULB_PATH: scene["ceiling_bulb"],
        }

    def reset(self, vehicle):
        self._robot = vehicle.robot
        self._bodies = {name: i for i, name in enumerate(self._robot.body_names)}
        self._wrist = self._bodies["arm_link6"]

    def _velocities(self):
        # Only transfer COM state from GPU for bodies in the current report.
        cache = {}

        def velocity_at(path, point):
            if path.startswith("/World/layout/SimpleRoom/"):
                return (0.0, 0.0, 0.0)
            if path not in cache:
                if path in self._objects:
                    body = self._objects[path].data
                    pose = body.root_com_pose_w.torch[0]
                    twist = body.root_com_vel_w.torch[0]
                elif path.startswith(self._robot_path):
                    index = self._bodies.get(path.rsplit("/", 1)[-1])
                    if index is None:
                        return None
                    pose = self._robot.data.body_com_pose_w.torch[0, index]
                    twist = self._robot.data.body_com_vel_w.torch[0, index]
                else:
                    return None
                cache[path] = pose[:3].tolist(), twist.tolist()
            return _point_velocity(*cache[path], point)

        return velocity_at

    def _sample_contacts(self):
        """Read GPU contact buffers via the PhysX tensor API, with force already in N."""

        import warp as wp

        view = self._view
        forces, positions, normals, gaps, counts, starts, ids = view.get_raw_contact_data(self._dt)
        counts = counts.numpy().tolist()
        if not any(counts):
            return []
        starts = starts.numpy().tolist()
        end = max(start + count for start, count in zip(starts, counts) if count)
        cpu_ids = wp.array(ids.numpy()[:end], dtype=wp.uint64, device="cpu")
        others = view.get_other_actor_paths_from_ids(cpu_ids)
        return _contact_points(
            self._sensors, counts, starts,
            *(tensor.numpy()[:end].tolist() for tensor in (forces, positions, normals, gaps)),
            others, self._velocities(),
        )

    def publish(self, stamp, episode_id, step):
        points = []
        if step > 0:
            # PhysX reports incoming joint reactions in the child-side joint
            # frame, about its anchor. These include inertial and gravity loads.
            values = self._robot.data.body_joint_wrench.torch[0, self._wrist].tolist()
            msg = self._wrench_type()
            msg.header.stamp = stamp
            msg.header.frame_id = "arm_joint6"
            force, torque = msg.wrench.force, msg.wrench.torque
            force.x, force.y, force.z, torque.x, torque.y, torque.z = values
            self._wrench.publish(msg)
            points = self._sample_contacts()
        payload = {
            "sim_time_ns": stamp.sec * 1_000_000_000 + stamp.nanosec,
            "episode_id": episode_id,
            "step": step,
            "frame_id": FRAMES.map,
            "contacts": points,
        }
        self._contacts.publish(self._string_type(data=json.dumps(payload, allow_nan=False)))
