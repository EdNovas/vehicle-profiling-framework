import dataclasses
from pathlib import Path

import numpy as np
import pytest
from conftest import decode, face, plate, white

from vehicle_profiling import masking
from vehicle_profiling.masking import MaskedImage, Masker, MaskingError

PLATE = (300, 300, 400, 340)
FACE = (100, 100, 140, 150)


@pytest.fixture
def pixels_before_encoding(monkeypatch):
    """The picture as it goes into the JPEG encoder."""
    seen = []
    original = masking.to_jpeg
    monkeypatch.setattr(masking, "to_jpeg", lambda picture: seen.append(picture.copy()) or original(picture))
    return seen


@pytest.mark.parametrize("missing", ["plate_model", "face_model", "open_images_model"])
@pytest.mark.parametrize("path", [None, "not/there.onnx"])
def test_a_missing_model_file_stops_the_masking(model_files, detections, missing, path):
    with pytest.raises(MaskingError, match=missing):
        Masker("rear", **{**model_files, missing: path})


def test_a_broken_model_file_stops_the_masking(model_files):
    with pytest.raises(MaskingError):
        Masker("rear", **model_files)                       # the real detectors with empty files


def test_only_the_masker_can_make_a_masked_image(make_masker):
    with pytest.raises(TypeError):
        MaskedImage(object(), jpeg=b"picture", boxes=())
    masked = make_masker().mask(white())
    with pytest.raises(TypeError):
        dataclasses.replace(masked, jpeg=b"another picture")
    with pytest.raises(dataclasses.FrozenInstanceError):
        masked.jpeg = b"another picture"


def test_a_plate_is_pure_black_with_its_padding(make_masker, detections, pixels_before_encoding):
    detections["plate_model"] = [plate(PLATE)]
    masked = make_masker().mask(white())
    picture = pixels_before_encoding[-1]
    assert (picture[297:343, 292:408] == 0).all()                       # 8% of 100 x 40 pixels on each side
    assert (picture[:290] == 255).all() and (picture[350:] == 255).all()
    assert (decode(masked.jpeg)[310:330, 310:390] == 0).all()           # still black in the JPEG file
    assert masked.boxes[0][0] == "plate"


def test_a_large_picture_stays_black_after_it_was_made_smaller(make_masker, detections, pixels_before_encoding):
    detections["plate_model"] = [plate((1001, 1003, 1208, 1077))]
    masked = make_masker().mask(white(1500, 2000))
    picture = pixels_before_encoding[-1]
    assert max(picture.shape) == 800
    kind, x0, y0, x1, y1 = masked.boxes[0]
    assert (picture[y0:y1, x0:x1] == 0).all() and x0 <= 1001 * 0.4 and x1 >= 1208 * 0.4


def test_uncertain_boxes_count_without_the_third_detector(make_masker, detections):
    masker = make_masker()
    detections["plate_model"] = [plate(PLATE, 0.15)]
    detections["face_model"] = [face(FACE, 0.3)]
    detections["open_images_model"] = [plate((10, 10, 60, 30), 0.05, "open images model")]
    assert masker.find(white()) == [("plate", PLATE), ("plate", (10, 10, 60, 30)), ("face", FACE)]


def test_a_large_box_needs_a_confirmation(make_masker, detections):
    masker, large = make_masker(), (100, 100, 300, 300)                 # 13% of the picture
    detections["face_model"] = [face(large, 0.7)]
    assert masker.find(white()) == []                                   # the front of a car, for example
    detections["open_images_model"] = [face(large, 0.1, "open images model")]
    assert masker.find(white()) == [("face", large)]
    detections["face_model"], detections["open_images_model"] = [face(large, 0.8)], []
    assert masker.find(white()) == [("face", large)]


@pytest.mark.parametrize("kind, box, detector, limit", [(plate, PLATE, "plate_model", 0.5),
                                                        (face, FACE, "face_model", 0.8)])
def test_with_the_third_detector_an_uncertain_box_needs_a_second_one(make_masker, detections, model_files, kind, box,
                                                                     detector, limit):
    masker = make_masker(urban_anonymizer=str(Path(model_files["plate_model"]).with_name("urban_anonymizer")))
    detections[detector] = [kind(box, limit - 0.01)]
    assert masker.find(white()) == []
    x0, y0, x1, y1 = box
    detections["open_images_model"] = [kind((x0 - 5, y0 - 2, x1 - 10, y1 - 2), 0.1, "open images model")]
    assert [found for _, found in masker.find(white())] == [(x0 - 5, y0 - 2, x1, y1)]     # both boxes are covered
    detections[detector], detections["open_images_model"] = [kind(box, limit)], []
    assert [found for _, found in masker.find(white())] == [box]


def test_a_front_view_loses_the_windshield(make_masker, detections, pixels_before_encoding):
    picture, vehicle = white(), (100, 100, 500, 400)
    picture[100:235, 100:500] = (0, 0, 255)                             # the upper 45% of the vehicle
    detections["plate_model"] = [plate(PLATE)]
    masked = make_masker("front").mask(picture, vehicle)
    result = pixels_before_encoding[-1]
    assert result.shape[:2] == (0.55 * 300 + 10, 420)
    assert not (result == (0, 0, 255)).all(axis=2).any()
    assert masked.boxes and (result == 0).any()


@pytest.mark.parametrize("vehicle", [None, (100, 100, 500, 479)])
def test_a_front_view_without_a_complete_vehicle_is_refused(make_masker, vehicle):
    with pytest.raises(MaskingError):
        make_masker("front").mask(white(), vehicle)


def test_the_original_picture_is_not_changed(make_masker, detections):
    detections["plate_model"] = [plate(PLATE)]
    picture = white()
    make_masker().mask(picture)
    assert (picture == 255).all()


def test_optional_glass_model(make_masker, pixels_before_encoding):
    masker = make_masker()
    masker._glass = lambda image: np.indices(image.shape[:2])[0] < 100   # the upper 100 rows are glass
    masker.mask(white())
    assert (pixels_before_encoding[-1][:100] == 0).all() and (pixels_before_encoding[-1][100:] == 255).all()
