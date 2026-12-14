import numpy as np
import pytest
from conftest import FPS, HEIGHT, WIDTH, boxes_of

from vehicle_profiling.counting import count_vehicles
from vehicle_profiling.crops import CropBank
from vehicle_profiling.detection import VideoInfo, box_table
from vehicle_profiling.mfcr import class_shares, final_class

CLASSES = {0: "car", 1: "pickup_truck", 2: "pedestrian"}


# ------------------------------------------------------------------------------------------------------------- MFCR
def test_mfcr_equation():
    # Two frames as a car and one larger box as a pickup truck: w = c (1 + 1000 r)
    weights = np.array([0.5 * 11.0, 0.4 * 21.0, 0.6 * 101.0])
    shares = class_shares([0, 0, 1], [0.5, 0.4, 0.6], [0.01, 0.02, 0.10], 3)
    assert shares == pytest.approx([weights[:2].sum() / weights.sum(), weights[2] / weights.sum(), 0.0])
    assert shares.sum() == pytest.approx(1.0)
    assert final_class([0, 0, 1], [0.5, 0.4, 0.6], [0.01, 0.02, 0.10], 3) == 1
    assert final_class([0, 0, 1], [0.5, 0.4, 0.6], [0.01, 0.02, 0.10], 3, alpha=0.0) == 0


def test_mfcr_needs_a_frame():
    with pytest.raises(ValueError):
        final_class([], [], [], 3)


# --------------------------------------------------------------------------------------------------- counting steps
def count(video, rows, zone=None):
    tracks, _ = count_vehicles(box_table(rows), CLASSES, video, VideoInfo(WIDTH, HEIGHT, FPS), zone)
    return tracks.loc[tracks["counted"], "track"].tolist()


def test_a_track_needs_30_frames(video):
    assert count(video, boxes_of(1, range(29))) == []
    assert count(video, boxes_of(1, range(30))) == [1]


def test_a_broken_track_is_counted_once(video):
    assert count(video, boxes_of(1, range(0, 35)) + boxes_of(2, range(45, 90))) == [1]


def test_tracks_that_are_far_apart_stay_two_vehicles(video):
    assert count(video, boxes_of(1, range(0, 35)) + boxes_of(2, range(45, 90), x0=150)) == [1, 2]


def test_tracks_at_the_same_time_stay_two_vehicles(video):
    assert count(video, boxes_of(1, range(0, 60)) + boxes_of(2, range(40, 80), x0=90)) == [1, 2]


def test_a_second_track_on_the_same_vehicle_is_removed(video):
    rows = boxes_of(1, range(0, 60)) + boxes_of(2, range(20, 28), x0=22)
    tracks, boxes = count_vehicles(box_table(rows), CLASSES, video, VideoInfo(WIDTH, HEIGHT, FPS))
    assert tracks["track"].tolist() == [1] and set(boxes["track"]) == {1}


def test_pedestrians_are_not_counted(video):
    assert count(video, boxes_of(1, range(60), class_id=2)) == []


def test_zone(video):
    rows = boxes_of(1, range(40))                          # the lower edge of the box moves from x = 50 to x = 128
    assert count(video, rows, zone=[[100, 120], [200, 120], [200, 200], [100, 200]]) == [1]
    assert count(video, rows, zone=[[200, 120], [300, 120], [300, 200], [200, 200]]) == []


def test_a_video_without_vehicles(video):
    assert count(video, []) == []


# ------------------------------------------------------------------------------------------------------------ crops
def test_best_crops_have_different_sizes_and_the_largest_comes_first():
    bank, image = CropBank(), np.zeros((1000, 1000, 3), np.uint8)
    for frame, side in enumerate([100, 200, 205, 300, 400, 210]):       # 100 pixels are less than 2.5% of the frame
        bank.add(7, frame, image, (50, 50, 50 + side, 50 + side))
    assert [crop.frame for crop in bank.crops(7)] == [4, 3, 5]
    crop = bank.crops(7)[0]
    assert crop.image.shape[:2] == (420, 420) and crop.vehicle_box == (10, 10, 410, 410)


def test_cut_off_vehicles_can_be_left_out():
    image, box = np.zeros((1000, 1000, 3), np.uint8), (50, 600, 450, 999)
    for skip, n in ((True, 0), (False, 1)):
        bank = CropBank(skip_cut_off=skip)
        bank.add(1, 0, image, box)
        assert len(bank.crops(1)) == n
