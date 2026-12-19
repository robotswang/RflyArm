"""Connect experiment topics to the active simulator, using a single ROS node."""

from __future__ import annotations

import json
import time

from std_msgs.msg import String

from simulation.engine.control import SimulationControl
from simulation.engine.episode import SceneReset
from simulation.ros.contact_sensing import ContactSensing
from simulation.ros.contract import TOPICS
from simulation.ros.sim_sensors import SimSensors
from simulation.ros.wrench_control import WrenchControl


class SimulationManager:
    def __init__(self, ros, sim, scene, vehicle, profile, bulb, platform_joint, rotors, markers):
        node = ros.node
        dt = sim.get_physics_dt()
        self.ros, self.sim, self.vehicle = ros, sim, vehicle
        self.rotors, self.markers = rotors, markers
        self.episode = SceneReset(sim, scene, vehicle, profile, bulb, platform_joint)
        self.contact = ContactSensing(node, scene, vehicle, dt)
        self.sensors = SimSensors(node, scene, vehicle, dt)
        self.wrench = WrenchControl(node, vehicle)
        self.status = node.create_publisher(String, TOPICS.sim_status, 10)
        scenario = "standard" if profile.initial_pose is None else "fixed"
        self.control = SimulationControl(
            dt, "hover" if profile.airborne else scenario,
            self._notify, self._configure, self._reset,
        )
        self.next_render = 0.0
        node.create_subscription(String, TOPICS.sim_command,
                                 lambda msg: self.control.receive("command", msg.data), 10)
        node.create_subscription(String, TOPICS.sim_config,
                                 lambda msg: self.control.receive("config", msg.data), 10)

    def _notify(self, status):
        self.status.publish(String(data=json.dumps(status, allow_nan=False)))

    def _configure(self, config):
        self.wrench.configure(config)
        self.sensors.configure(config)

    def _reset(self, config, episode_id, sim_time_ns):
        self.episode.restore(config)
        vehicle = self.vehicle
        self.ros.bind_controllers(
            vehicle.gripper, vehicle.arm, vehicle.flight,
            vehicle.request_takeoff, lambda: vehicle.active, self.episode.bulb,
        )
        self.ros.publish_accumulator = 0.0
        self.contact.reset(vehicle)
        self.sensors.reset(vehicle, config)
        self.wrench.reset(vehicle)
        self.wrench.configure(config)
        self.rotors.angles.zero_()
        self.rotors.angular_velocity.zero_()
        self.rotors.cumulative_rotation.zero_()
        self.rotors.sync_to_usd()
        self.markers.update_arm(vehicle)
        self.markers.update_ceiling(self.episode.scene, observe=False)
        self.ros.publish_states(sim_time_ns, 0, force=True)
        self._sample(sim_time_ns, episode_id, 0)

    def _sample(self, ns, episode, step):
        stamp = self.ros._stamp(ns)
        for source in (self.wrench, self.sensors, self.contact):
            source.publish(stamp, episode, step)

    def advance_requested(self):
        if self.control.can_advance:
            return True
        self.control.heartbeat()
        now = time.monotonic()
        if now >= self.next_render and self.sim.has_gui:
            self.sim.render()
            self.next_render = now + 1 / 30
        time.sleep(0.003)
        return False

    def publish(self, dt):
        control = self.control
        finished = control.count_step()
        if self.ros.publish_states(control.sim_time_ns, dt, force=finished):
            self._sample(control.sim_time_ns, control.episode_id, control.step_id)
        control.after_publish(finished)
