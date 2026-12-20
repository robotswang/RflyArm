"""Contact reports, local wrist reactions and episode boundaries without Kit."""

import json
import sys
from types import SimpleNamespace as Record
from unittest.mock import MagicMock

import pytest

from simulation.ros.contact_sensing import (
    ContactSensing,
    _contact_points,
    _point_velocity,
    _slip_speed,
    enable_contact_reports,
)


def test_slip_uses_both_contact_velocities_and_includes_rotation():
    a = _point_velocity((1, 2, 3), (0, 0, 1, 0, 0, 2), (1.5, 2, 3))
    b = _point_velocity((1, 2, 4), (0, 0.3, 0, 0, 0, 0), (1.5, 2, 3))
    assert a == (0, 1, 1)
    assert _slip_speed(a, b, (0, 0, 1)) == pytest.approx(0.7)
    assert _slip_speed(a, None, (0, 0, 1)) is None


def test_gpu_contact_offsets_normal_force_and_duplicate_pairs():
    velocities = {"/gripper_l1": (3, 8, 4), "/ground": (0, 0, 0)}
    points = _contact_points(
        sensors=["/none", "/gripper_l1", "/ground"],
        counts=[0, 1, 1],
        starts=[0, 1, 0],
        forces=[[10], [10]],
        positions=[[2, 3, 4], [2, 3, 4]],
        normals=[[0, -1, 0], [0, 1, 0]],
        gaps=[[-0.001], [-0.001]],
        others=["/gripper_l1", "/ground"],
        velocity_at=lambda actor, pos: velocities[actor],
    )
    assert points == [{
        "actors": ["/gripper_l1", "/ground"],
        "position_m": [2, 3, 4],
        "normal": [0, 1, 0],
        "force_n": [0, 10, 0],
        "normal_force_n": 10,
        "slip_m_s": 5,
        "separation_m": -0.001,
    }]


def test_wrist_and_contacts_never_replay_last_step_after_reset():
    sensor = ContactSensing.__new__(ContactSensing)
    sensor._wrench_type = MagicMock
    sensor._wrench = MagicMock()
    sensor._contacts = MagicMock()
    sensor._string_type = Record
    sensor._robot = MagicMock()
    sensor._wrist = 3
    sensor._dt = 0.004
    sensor._sample_contacts = MagicMock(return_value=[])
    sensor._robot.data.body_joint_wrench.torch[0, 3].tolist.return_value = [1, 2, 3, 4, 5, 6]
    stamp = Record(sec=2, nanosec=123)
    sensor.publish(stamp, episode_id=1, step=3)
    msg = sensor._wrench.publish.call_args.args[0]
    assert msg.header.frame_id == "arm_joint6"
    assert msg.header.stamp is stamp
    assert msg.wrench.force.z == 3
    assert msg.wrench.torque.x == 4

    sensor.reset(Record(robot=Record(body_names=["arm_link6"])))
    assert sensor._wrist == 0
    sensor.publish(stamp, episode_id=2, step=0)
    sensor._wrench.publish.assert_called_once()
    sensor._sample_contacts.assert_called_once()
    current = sensor._contacts.publish.call_args.args[0]
    assert json.loads(current.data) == {
        "sim_time_ns": 2_000_000_123,
        "episode_id": 2,
        "step": 0,
        "frame_id": "map",
        "contacts": [],
    }


def test_setup_enables_processing_and_individual_reports(monkeypatch):
    # PhysxManager suppresses all contact processing by default even when
    # individual actors have their contact report schema.
    settings = MagicMock()
    monkeypatch.setitem(sys.modules, "isaaclab.app.settings_manager",
                        Record(get_settings_manager=lambda: settings))
    monkeypatch.setitem(sys.modules, "simulation.world.scene_config",
                        Record(RFLYARM_PRIM_PATH="/test/robot"))
    pxr = MagicMock()
    body = MagicMock()
    pxr.Usd.PrimRange.return_value = [body]
    monkeypatch.setitem(sys.modules, "pxr", pxr)
    enable_contact_reports(MagicMock())
    settings.set.assert_called_once_with("/physics/disableContactProcessing", False)
    apply = pxr.PhysxSchema.PhysxContactReportAPI.Apply
    assert apply.call_count == 3
    apply.return_value.CreateThresholdAttr.return_value.Set.assert_called_with(0.0)
