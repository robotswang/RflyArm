"""Unit tests for the process-independent dataset contract."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bulb_removal_il.schema import (
    ACTION_KEY,
    ARM_JOINT_LIMITS_RAD,
    HAND_IMAGE_KEY,
    HEAD_IMAGE_KEY,
    IMAGE_KEYS,
    NORMALIZED_GRIPPER_STATE_ENV,
    STATE_KEY,
    clip_policy_action,
    gripper_angle_to_normalized,
    gripper_normalized_to_angle,
    lerobot_features,
    validate_action,
    validate_state,
)


def test_lerobot_feature_contract_is_dual_camera_six_dof() -> None:
    features = lerobot_features()
    assert IMAGE_KEYS == (HEAD_IMAGE_KEY, HAND_IMAGE_KEY)
    assert set(features) == {HEAD_IMAGE_KEY, HAND_IMAGE_KEY, STATE_KEY, ACTION_KEY}
    for image_key in IMAGE_KEYS:
        assert features[image_key]["dtype"] == "video"
        assert features[image_key]["shape"] == (480, 640, 3)
    assert features[STATE_KEY]["shape"] == (6,)
    assert features[ACTION_KEY]["shape"] == (6,)


def test_action_normalizes_binary_gripper_without_changing_joint_targets() -> None:
    action = validate_action(np.array([0.1, -0.1, 0.2, 0.3, -0.4, -0.001], dtype=np.float32))
    np.testing.assert_allclose(action[:5], [0.1, -0.1, 0.2, 0.3, -0.4])
    assert action.dtype == np.float32
    assert action[-1] == -1.0
    assert validate_action([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])[-1] == 1.0


def test_state_and_gripper_conversion_are_bounded() -> None:
    state = validate_state([0.0, 0.0, 0.0, 0.0, 0.0, math.pi / 6.0 + 1.0e-6])
    assert state[-1] == pytest.approx(math.pi / 6.0)
    assert gripper_angle_to_normalized(-math.pi / 6.0) == -1.0
    assert gripper_angle_to_normalized(math.pi / 6.0) == 1.0
    assert gripper_angle_to_normalized(0.0) == pytest.approx(0.0)
    assert gripper_normalized_to_angle(-1.0) == pytest.approx(-math.pi / 6.0)
    assert gripper_normalized_to_angle(1.0) == pytest.approx(math.pi / 6.0)


def test_state_accepts_normalized_ros_gripper_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(NORMALIZED_GRIPPER_STATE_ENV, "1")
    state = validate_state([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert state[-1] == pytest.approx(math.pi / 6.0)


def test_invalid_actions_and_states_are_rejected() -> None:
    with pytest.raises(ValueError, match="arm_joint2"):
        validate_action([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="gripper state angle"):
        validate_state([0.0, 0.0, 0.0, 0.0, 0.0, 1.1])


def test_policy_output_is_clipped_only_at_inference_boundary() -> None:
    action = clip_policy_action([10.0, -10.0, 10.0, 10.0, -10.0, -0.2])
    assert action[-1] == -1.0
    for value, (lower, upper) in zip(action[:5], ARM_JOINT_LIMITS_RAD, strict=True):
        assert lower < value < upper
    with pytest.raises(ValueError):
        validate_action([10.0, 0.0, 0.0, 0.0, 0.0, -1.0])
