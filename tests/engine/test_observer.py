"""The experiment preview must work independently of ROS sensor publishing."""

from unittest.mock import Mock, call

import numpy as np
import pytest

from simulation.engine.loop import run_loop
from simulation.visualization.observer import Observer, framing


def test_observer_follows_root_below_ceiling():
    low_eye, low_aim = framing((0, 0, 0.345))
    high_eye, high_aim = framing((1, 2, 7.75))
    assert low_eye[2] > low_aim[2]
    assert high_eye[2] < high_aim[2] < 8.0
    assert high_eye[:2] == pytest.approx((low_eye[0] + 1, low_eye[1] + 2))
    assert high_aim[:2] == pytest.approx((low_aim[0] + 1, low_aim[1] + 2))


def test_preview_reuses_one_body_measurement_at_render_cadence():
    app, ops = Mock(), Mock()
    app.is_running.side_effect = [True] * 10 + [False]
    poses = [(1, 2, 3), (1, 2, 4)]
    ops.rotors.sync_to_usd.side_effect = poses
    run_loop(
        app, ops.sim, ops.scene, dt=0.004, vehicle=ops.vehicle, ros=ops.ros,
        cameras=ops.cameras, markers=ops.markers, rotors=ops.rotors, observer=ops.observer,
    )
    assert ops.rotors.sync_to_usd.call_count == 2
    assert ops.observer.update.call_args_list == [call(pose) for pose in poses]
    assert ops.ros.publish_states.call_count == 10


def test_only_complete_jpeg_frames_replace_the_previous_preview(tmp_path, monkeypatch):
    # Kit bundles Pillow. A CPU-only test interpreter may omit it.
    image_module = pytest.importorskip("PIL.Image")

    observer = Observer.__new__(Observer)
    observer.destination = tmp_path / "preview.jpg"
    observer.deadline = 0.0
    observer.pump, observer.rgb, observer.gf, observer.transform = Mock(), Mock(), Mock(), Mock()
    observer.rgb.get_data.side_effect = [np.zeros((9, 16, 4), dtype=np.uint8), np.empty(0)]
    clock = Mock(side_effect=[1, 1.001, 2])
    monkeypatch.setattr("simulation.visualization.observer.time", Mock(monotonic=clock))
    pose = (0, 0, 1)
    observer.update(pose)
    first_frame = observer.destination.read_bytes()
    with image_module.open(observer.destination) as image:
        assert (image.size, image.mode, image.format) == ((16, 9), "RGB", "JPEG")
    observer.update(pose)  # Too soon to render again.
    observer.update(pose)  # Empty render buffer.
    assert observer.pump.call_count == 2
    assert observer.destination.read_bytes() == first_frame
    assert list(tmp_path.iterdir()) == [observer.destination]
