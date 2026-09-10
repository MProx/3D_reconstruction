import numpy as np


class Config:
    # Log level:
    LOG_LEVEL = "INFO"

    # Camera intrinsic matrix. Obtained using the calibrate.py script.
    CAMERA_INTRINSIC_MATRIX = np.array(
        [
            [930.74643917, 0.0, 598.22607827],
            [0.0, 925.96257679, 363.99668197],
            [0.0, 0.0, 1.0],
        ]
    )

    # Distortion coefficients. Obtained using the calibrate.py script.
    CAMERA_DISTORTION_COEFFICIENTS = np.array(
        [0.05345504, -0.25279083, 0.00164298, -0.00305356, 0.09785078]
    )

    # NUM_DISPARITIES the closest distance that can be measured: too small and near
    # objects drop out, too large and everything gets noisier and slower. Must be a
    # multiple of 16
    NUM_DISPARITIES = 256

    # Matched block size. It must be an odd number >=1 . Normally, it should be
    # somewhere in the 3..11 range
    BLOCK_SIZE = 3

    # How far behind the closest point a point may sit and still be drawn,
    # measured in baseline units rather than metres because the essential matrix
    # leaves the baseline length unknown. Trims the background away so the
    # subject fills the plot instead of being squashed against the near edge.
    MAX_DEPTH = 10.0

    # Most points drawn in the rotatable 3D view. Matplotlib redraws every point
    # on each mouse drag, so raising this trades smooth rotation for detail
    POINT_CLOUD_MAX_POINTS = 50000
