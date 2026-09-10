"""Tests for the MAX_DEPTH clipping in main.py.

MAX_DEPTH is measured from the closest surviving point rather than from the
camera, so these tests pin that relative behaviour down: what the cutoff is
measured from, that the mask handed in is not edited, and -- the part that is
easy to get wrong -- that the far points are gone before the point cloud is
thinned to POINT_CLOUD_MAX_POINTS, so the budget is spent on the subject.

Matplotlib is replaced with a mock throughout, since a plotting window cannot
be opened non-interactively.
"""

from unittest.mock import Mock

import numpy as np
import pytest

from main import App

# A near slab and a far slab, further apart than any MAX_DEPTH used here so the
# clip has an unambiguous right answer
NEAR_DEPTH, FAR_DEPTH = 2.0, 100.0
IMAGE_HEIGHT, IMAGE_WIDTH = 100, 100


@pytest.fixture
def app():
    return App()


@pytest.fixture
def split_depth():
    """A depth map whose left half is near the camera and right half is far."""
    depth = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), FAR_DEPTH, dtype=np.float32)
    depth[:, : IMAGE_WIDTH // 2] = NEAR_DEPTH
    return depth


def test_clip_to_max_depth_keeps_only_points_near_the_closest(app, split_depth):
    app.cfg.MAX_DEPTH = 10.0
    in_range = np.ones_like(split_depth, dtype=bool)

    within_max_depth = app.clip_to_max_depth(split_depth, in_range)

    assert within_max_depth.sum() == IMAGE_HEIGHT * IMAGE_WIDTH // 2
    assert np.array_equal(within_max_depth, split_depth == NEAR_DEPTH)


def test_clip_to_max_depth_measures_from_the_closest_point_not_the_camera(
    app, split_depth
):
    # Short of the far slab measured from the camera, but past it measured from
    # the near slab, so a cutoff applied to the raw depth would drop the far
    # points that this one has to keep
    app.cfg.MAX_DEPTH = FAR_DEPTH - 1.0
    in_range = np.ones_like(split_depth, dtype=bool)

    within_max_depth = app.clip_to_max_depth(split_depth, in_range)

    assert within_max_depth.all()


def test_clip_to_max_depth_ignores_points_already_excluded(app, split_depth):
    app.cfg.MAX_DEPTH = 10.0

    # Drop the near slab first: the cutoff must then follow the far slab up
    in_range = split_depth == FAR_DEPTH
    within_max_depth = app.clip_to_max_depth(split_depth, in_range)

    assert np.array_equal(within_max_depth, in_range)


def test_clip_to_max_depth_returns_a_new_mask(app, split_depth):
    app.cfg.MAX_DEPTH = 10.0
    in_range = np.ones_like(split_depth, dtype=bool)

    within_max_depth = app.clip_to_max_depth(split_depth, in_range)

    assert within_max_depth is not in_range
    assert in_range.all()


def test_far_points_are_dropped_before_the_point_limit(app, split_depth, monkeypatch):
    app.cfg.MAX_DEPTH = 10.0

    # Below the number of near points, so the cloud is definitely thinned. Were
    # the far points still present at that moment they would take up roughly
    # half of this budget.
    app.cfg.POINT_CLOUD_MAX_POINTS = 1000

    points_3d = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.float32)
    points_3d[:, :, 2] = split_depth
    rectified_left = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 128, dtype=np.uint8)

    mock_plt = Mock()
    monkeypatch.setattr("main.plt", mock_plt)

    app.plot_point_cloud(
        rectified_left, points_3d, np.ones_like(split_depth, dtype=bool)
    )

    # ax1 and ax2 are the same mock, and only ax2 scatters
    axis = mock_plt.figure.return_value.add_subplot.return_value
    assert axis.scatter.call_count == 1

    # scatter is called positionally as (plot_x, plot_y, plot_z), where plot_y
    # is the depth axis
    _, plotted_depth, _ = axis.scatter.call_args.args
    assert len(plotted_depth) == app.cfg.POINT_CLOUD_MAX_POINTS
    assert (plotted_depth == NEAR_DEPTH).all()
