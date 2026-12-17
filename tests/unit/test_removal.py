import math
from unittest.mock import Mock

import pytest

from tasks.bulb_removal.metrics import loosened_degrees


@pytest.mark.parametrize(
    "remaining,loosened", [(180.0, 0.0), (150.0, 30.0), (0.0, 180.0), (-0.02, 180.0)]
)
def test_progress_degrees(remaining, loosened):
    assert loosened_degrees(remaining) == loosened


@pytest.mark.parametrize(
    "limit,remaining,success", [(None, 145.0, True), (30.0, 150.0, True), (30.0, 151.0, False)]
)
def test_one_stroke_metric_and_cleanup(limit, remaining, success):
    pytest.importorskip("rclpy")
    from tasks.bulb_removal.sequence import SingleStrokeClient

    client = Mock(minimum_rotation_deg=limit, sim_time_s=1.25)
    client._sample_rotation_state.return_value = (0.3, remaining)
    if success:
        SingleStrokeClient.execute_stroke(client)
    else:
        with pytest.raises(RuntimeError, match="threshold"):
            SingleStrokeClient.execute_stroke(client)
    assert client.final_rotation_rad == pytest.approx(math.radians(180.0 - remaining))
    assert client.final_rotation_sim_time_s == 1.25
    assert client._move_ee.call_count == 4
    client._stop_position_deviation_monitor.assert_called_once()
