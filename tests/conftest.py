"""Shared helpers. All pictures are drawn by code, and no test needs a model file, a key or the internet."""
import cv2
import numpy as np
import pytest

from vehicle_profiling import masking
from vehicle_profiling.masking import Candidate, Masker

WIDTH, HEIGHT, FPS = 320, 240, 30.0                                  # size and frame rate of the drawn video
DETECTORS = {"plate_model": "_PlateModel", "face_model": "_FaceModel", "open_images_model": "_OpenImagesModel",
             "urban_anonymizer": "_UrbanAnonymizer"}


@pytest.fixture
def model_files(tmp_path):
    """Empty files in the place of the masking models."""
    folder = tmp_path / "models"
    folder.mkdir()
    for name in DETECTORS:
        (folder / name).write_bytes(b"")
    return {name: str(folder / name) for name in DETECTORS if name != "urban_anonymizer"}


@pytest.fixture
def detections(monkeypatch):
    """The boxes that the fake detectors report: {setting name of the model: [Candidate, ...]}."""
    reported = {name: [] for name in DETECTORS}
    for name, class_name in DETECTORS.items():
        monkeypatch.setattr(masking, class_name, lambda path, name=name: lambda image: list(reported[name]))
    return reported


@pytest.fixture
def make_masker(model_files, detections):
    """Masker with fake detectors."""
    return lambda view="rear", **options: Masker(view, **model_files, **options)


@pytest.fixture
def video(tmp_path):
    """A red car that drives through the picture for 90 frames."""
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    for f in range(90):
        image = np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
        cv2.rectangle(image, (20 + 2 * f, 100), (80 + 2 * f, 140), (0, 0, 255), -1)
        writer.write(image)
    writer.release()
    return path


def boxes_of(track, frames, x0=20, class_id=0):
    """Tracked boxes of a vehicle of 60 x 40 pixels that moves 2 pixels to the right per frame."""
    return [(f, track, class_id, 0.8, x0 + 2 * f, 100, x0 + 2 * f + 60, 140) for f in frames]


def plate(box, score=0.9, detector="plate model"):
    return Candidate("plate", detector, box, score)


def face(box, score=0.9, detector="face model"):
    return Candidate("face", detector, box, score)


def white(height=480, width=640):
    return np.full((height, width, 3), 255, np.uint8)


def decode(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


class FakeGemini:
    """Stands in for google.genai.Client. It keeps what would have been sent."""

    def __init__(self, reply="Make: Honda\nModel: CR-V\nYear: 2017-2022\nColor: Blue\nType: SUV"):
        self.reply, self.requests, self.models = reply, [], self

    def generate_content(self, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        return type("Reply", (), {"text": self.reply})()
