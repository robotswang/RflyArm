"""Name discovery must not assume a particular ROS message or QoS."""

from unittest.mock import Mock, patch

import pytest


def test_topic_discovery_uses_names_only():
    pytest.importorskip("rclpy")
    from tools.probe_ros import check_topic_names

    node = Mock()
    node.get_topic_names_and_types.side_effect = [
        [("/rosout", [])],
        [("/parameter_events", []), ("/clock", ["new/type"])],
    ]
    baseline = {"graph": {"pub /clock": ["old/type", "RELIABLE"]}}
    with patch("rclpy.spin_once") as spin:
        assert check_topic_names(node, baseline, 10) == ["/clock"]
        spin.assert_called_once()
    node.create_subscription.assert_not_called()


def test_topic_discovery_reports_missing_and_extra_names():
    pytest.importorskip("rclpy")
    from tools.probe_ros import check_topic_names

    node = Mock()
    node.get_topic_names_and_types.return_value = [("/renamed", [])]
    with pytest.raises(SystemExit, match="missing=.*clock.*unexpected=.*renamed"):
        check_topic_names(node, {"graph": {"pub /clock": []}}, 0)
