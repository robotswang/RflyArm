"""ROS graph discovery can lag the first state message."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.check_flight import command_endpoints_ready


def test_waits_for_both_command_subscribers():
    bridge = SimpleNamespace(node_name="rflyarm_bridge")
    node = Mock()
    node.get_subscriptions_info_by_topic.side_effect = [[], [bridge], [bridge], [bridge]]
    assert not command_endpoints_ready(node)
    assert command_endpoints_ready(node)


@pytest.mark.parametrize("names", [["other"], ["rflyarm_bridge", "rflyarm_bridge"]])
def test_rejects_an_unexpected_subscriber_even_during_discovery(names):
    node = Mock()
    node.get_subscriptions_info_by_topic.side_effect = [[], [SimpleNamespace(node_name=n) for n in names]]
    with pytest.raises(RuntimeError, match="Unexpected simulation subscribers"):
        command_endpoints_ready(node)


def test_unnamed_fastdds_endpoint_is_not_ready_to_receive_commands():
    node = Mock()
    unnamed = SimpleNamespace(node_name="_NODE_NAME_UNKNOWN_")
    bridge = SimpleNamespace(node_name="rflyarm_bridge")
    node.get_subscriptions_info_by_topic.side_effect = [
        [unnamed], [bridge], [bridge], [bridge],
    ]
    assert not command_endpoints_ready(node)
    assert command_endpoints_ready(node)
