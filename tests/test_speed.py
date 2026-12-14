import cv2
import numpy as np
import pandas as pd
import pytest

from vehicle_profiling.detection import box_table
from vehicle_profiling.speed import RoadPlane, raw_speeds, smooth, track_speeds

FPS = 30.0
CORNERS = [[300, 200], [420, 200], [560, 400], [180, 400]]          # far left, far right, near right, near left
TO_IMAGE = cv2.getPerspectiveTransform(np.float32([[0, 0], [3.5, 0], [3.5, 10], [0, 10]]), np.float32(CORNERS))


def in_image(meters):
    """Image position of points on the road."""
    return cv2.perspectiveTransform(np.float64(meters).reshape(-1, 1, 2), TO_IMAGE).reshape(-1, 2)


def test_a_vehicle_at_constant_speed():
    along = 1.0 + 50 / 3.6 * np.arange(18) / FPS                     # 50 km/h
    feet = in_image(np.column_stack([np.full(18, 1.7), along]))
    boxes = box_table([(f, 4, 0, 0.9, x - 30, y - 40, x + 30, y) for f, (x, y) in enumerate(feet)])
    assert track_speeds(boxes, RoadPlane(CORNERS, 3.5, 10), FPS)[4] == pytest.approx(50, abs=1.0)


def test_smoothing():
    assert smooth([np.nan, 40.0, 50.0, 60.0])[1:] == pytest.approx([40, 41, 42.9])


def test_the_two_positions_are_at_most_five_frames_apart():
    positions = [[0, x] for x in (0, 1, 2, 3, 4, 5, 60)]
    speeds = raw_speeds([0, 1, 2, 3, 4, 5, 20], positions, FPS)
    assert np.isnan(speeds[[0, 1, 6]]).all()                         # the last position comes after a gap
    assert speeds[2:6] == pytest.approx(3.6 * 1.0 * FPS)


def test_wheelbase_scale():
    plane = RoadPlane(CORNERS, 3.5, 10)
    wheels = in_image([[1, 2.0], [1, 4.7], [2, 3.0], [2, 5.0]])      # 2.7 m and 2.0 m apart on the drawn road
    marks = pd.DataFrame({"vehicle": [1, 2], "front_x": wheels[[1, 3], 0], "front_y": wheels[[1, 3], 1],
                          "rear_x": wheels[[0, 2], 0], "rear_y": wheels[[0, 2], 1], "wheelbase_cm": [297, 240]})
    assert plane.use_wheelbases(marks) == pytest.approx(np.median([2.97 / 2.7, 2.40 / 2.0]), rel=1e-4)
    distance = np.linalg.norm(np.subtract(*plane.project(in_image([[1, 2], [1, 3]]))))
    assert distance == pytest.approx(plane.scale, rel=1e-4)


@pytest.mark.parametrize("order", [(1, 0, 3, 2), (0, 1, 3, 2)])
def test_points_in_the_wrong_order(order):
    with pytest.raises(ValueError):
        RoadPlane([CORNERS[i] for i in order], 3.5, 10)


def test_the_position_of_the_image_origin_does_not_matter():
    shifted = [[x + 100, y + 5000] for x, y in CORNERS]              # the origin is far above the horizon
    for dx, dy, points in ((0, 0, CORNERS), (100, 5000, shifted)):
        meters = RoadPlane(points, 3.5, 10).project([[360 + dx, 300 + dy]])
        assert meters == pytest.approx(RoadPlane(CORNERS, 3.5, 10).project([[360, 300]]), abs=1e-2)


def test_above_the_horizon_there_is_no_position():
    assert np.isnan(RoadPlane(CORNERS, 3.5, 10).project([[360, 10]])).all()
