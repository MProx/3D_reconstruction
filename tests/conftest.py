import itertools
from unittest.mock import Mock

import numpy as np
import pytest

MOCK_FRAME_HEIGHT, MOCK_FRAME_WIDTH, MOCK_FRAME_CHANNELS = 60, 160, 3


@pytest.fixture
def make_frame():
    """Factory for flat single-colour frames, identifiable by their fill value."""

    def _make_frame(fill=10):
        return np.full(
            shape=(MOCK_FRAME_HEIGHT, MOCK_FRAME_WIDTH, MOCK_FRAME_CHANNELS),
            fill_value=fill,
            dtype=np.uint8,
        )

    return _make_frame


@pytest.fixture(autouse=True)
def mock_cv2_video_capture(monkeypatch, make_frame):

    mock_camera = Mock()

    # each read() call hands back a fresh frame instead of the same one over and
    # pver. The fill value climbs 10, 20, 30... with each call.
    fill_values = itertools.count(start=10, step=10)
    mock_camera.read.side_effect = lambda: (True, make_frame(next(fill_values)))

    mock_video_capture = Mock()
    mock_video_capture.return_value = mock_camera

    monkeypatch.setattr("src.camera.cv2.VideoCapture", mock_video_capture)

    return mock_video_capture, mock_camera
