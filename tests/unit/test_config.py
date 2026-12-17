import math

import pytest

from rflyarm.config import load_config
from rflyarm.core import robot_spec
from rflyarm.core.assets import URDF_PATH, WORLD_DIR
from simulation.robot import spec


def test_assets_and_legacy_spec(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert (WORLD_DIR / "World0.usd").is_file() and URDF_PATH.is_file()
    assert spec.ACTIVE_JOINT_NAMES is robot_spec.ACTIVE_JOINT_NAMES
    for x in (-1, 0, 1):
        angle = spec.gripper_normalized_to_angle_rad(x)
        assert angle == pytest.approx(x * math.pi / 6)
        assert spec.gripper_angle_rad_to_normalized(angle) == pytest.approx(x)


def test_sensor_precedence(tmp_path):
    config = tmp_path / "profile.yaml"
    config.write_text("cameras: false\n")
    profile = load_config(config)
    assert not profile.cameras and profile.lidar
    assert profile.with_environment({"RFLYARM_ENABLE_CAMERAS": "1"}).cameras


@pytest.mark.parametrize("invalid", ["cameras: 0", "camras: true", "physics_hz: 60"])
def test_reject_invalid_profile(tmp_path, invalid):
    config = tmp_path / "bad.yaml"
    config.write_text(invalid)
    with pytest.raises(ValueError):
        load_config(config)


def test_urdf_kinematics_round_trip():
    from simulation.robot.arm_kinematics import FlightArmKinematics

    arm = FlightArmKinematics()
    joints = [0.1, -0.1, 0.25, 0.3, 0.1]
    expected = arm.forward(joints)
    result = arm.solve(expected, seed=[0.0, -0.1, 0.25, 0.3, 0.1])
    assert arm.forward(result).as_message_data() == pytest.approx(expected.as_message_data(), abs=1e-4)
