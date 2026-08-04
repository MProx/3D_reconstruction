import cv2
from cv2.typing import MatLike

from src.exceptions import CameraCaptureError
from src.logger import Logger

logger = Logger()


class Camera:
    def __init__(self):
        self.cam_ = cv2.VideoCapture(0)
        if not self.cam_.isOpened():
            raise RuntimeError("Could not open camera 0")

    def capture_image(self) -> MatLike:
        ok, frame = self.cam_.read()
        if not ok:
            raise CameraCaptureError("Failed to read a frame from the camera")
        return frame

    def close(self):
        self.cam_.release()
