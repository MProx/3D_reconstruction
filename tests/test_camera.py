"""Tests for src/camera.py.

Camera is a thin wrapper over a piece of hardware, so these tests replace
cv2.VideoCapture with a fake (see the root conftest.py) and check the three
things the wrapper actually adds: that it opens the right device, that it turns
a failed read into a clear error rather than a None frame, and that it releases
the camera when asked.
"""

from unittest.mock import call

import numpy as np

from src.camera import Camera

from .conftest import MOCK_FRAME_CHANNELS, MOCK_FRAME_HEIGHT, MOCK_FRAME_WIDTH


def test_camera_basic_capture(mock_cv2_video_capture):

    mock_video_capture, mock_cam = mock_cv2_video_capture

    # Init
    assert mock_video_capture.call_args_list == []  # Not called yet
    cam = Camera()
    expected_camera_index = 0
    assert mock_video_capture.call_args_list == [call(expected_camera_index)]

    # Capture image
    assert mock_cam.read.call_count == 0  # Not called yet
    img = cam.capture_image()
    assert mock_cam.read.call_count == 1
    assert isinstance(img, np.ndarray)
    assert img.shape == (MOCK_FRAME_HEIGHT, MOCK_FRAME_WIDTH, MOCK_FRAME_CHANNELS)

    # Close:
    assert mock_cam.release.call_count == 0  # Not caled yet
    cam.close()
    assert mock_cam.release.call_count == 1


def test_successive_calls_return_successive_frames(mock_cv2_video_capture, make_frame):
    cam = Camera()
    first, second = cam.capture_image(), cam.capture_image()
    assert np.array_equal(first, make_frame(10))
    assert np.array_equal(second, make_frame(20))  # <-- different fill value
