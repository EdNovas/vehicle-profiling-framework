"""Camera type, vehicle detection and ByteTrack (Sections 2.3 to 2.5 of the paper).

The gate model looks at the first frames of a video and decides between two detectors: the traffic expert for
high-angle traffic cameras and the street expert for street-level videos. ByteTrack then follows the detected
vehicles from frame to frame. Everything here runs on this computer.
"""
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Without these two settings Ultralytics sends anonymous usage statistics and can download or install missing files.
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

GATE_FRAMES = 15                   # the gate model votes over the first 15 frames
GATE_TRAFFIC_CLASS = "traffic_cam"

# Traffic cameras: counting steps 1 and 2 of Section 2.5. With agnostic_nms, only the box with the higher score is
# kept when two boxes largely overlap, whatever their types are. The tracker file starts a new track only at a score
# of at least 0.5. Street-level videos use the default settings of the detector and of ByteTrack.
TRACKER_SETTINGS = {
    "traffic": {"tracker": str(Path(__file__).parent / "data" / "bytetrack_traffic.yaml"), "agnostic_nms": True},
    "street": {"tracker": "bytetrack.yaml"},
}

# Class names that stand for motor vehicles. The traffic expert has the classes of MIO-TCD and the street expert
# those of Objects365. All other classes (for example bicycle and pedestrian) are not counted.
MOTOR_VEHICLES = {
    "car", "suv", "sports car", "van", "work van", "pickup truck", "ambulance", "motorized vehicle",
    "truck", "single unit truck", "articulated truck", "heavy truck", "fire truck", "machinery vehicle",
    "bus", "motorcycle",
}

BOX = ["x1", "y1", "x2", "y2"]
COLUMNS = ["frame", "track", "class_id", "score"] + BOX


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float


def plain_class(name):
    """'Pickup Truck' and 'pickup_truck' -> 'pickup truck'."""
    return name.lower().replace("_", " ")


def is_motor_vehicle(class_name):
    return plain_class(class_name) in MOTOR_VEHICLES


def load_yolo(path):
    """YOLO model from a local weight file. A missing file is an error and is never downloaded."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"weight file not found: {path}")
    from ultralytics import YOLO
    return YOLO(str(path))


def read_frames(path, limit=None):
    """Yield (frame number, image) for a video, at most `limit` frames."""
    capture = cv2.VideoCapture(str(path))
    try:
        number = 0
        while limit is None or number < limit:
            ok, image = capture.read()
            if not ok:
                break
            yield number, image
            number += 1
    finally:
        capture.release()


def video_info(path):
    """Frame size and frame rate of a video."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    ok, image = capture.read()
    capture.release()
    if not ok or not fps > 0:
        raise ValueError(f"cannot read the video {path}")
    return VideoInfo(width=image.shape[1], height=image.shape[0], fps=float(fps))


def camera_type(gate, video_path):
    """'traffic' or 'street': the vote of the gate model over the first frames (a tie gives 'street')."""
    votes = Counter()
    for _, image in read_frames(video_path, limit=GATE_FRAMES):
        result = gate(image, verbose=False)[0]
        votes[result.names[int(result.probs.top1)] == GATE_TRAFFIC_CLASS] += 1
    return "traffic" if votes[True] > votes[False] else "street"


def track_video(model, video_path, camera):
    """Yield (frame number, image, boxes) for every frame, with the boxes as rows in the order of COLUMNS.

    Use a new model object for each video: Ultralytics keeps the tracker and its settings inside the model object.
    """
    if getattr(model, "predictor", None) is not None:
        raise ValueError("this model object was already used; load the weights again for the next video")
    for number, image in read_frames(video_path):
        result = model.track(image, persist=True, verbose=False, **TRACKER_SETTINGS[camera])[0]
        yield number, image, _rows(result.boxes, number)


def _rows(boxes, number):
    if boxes is None or boxes.id is None:
        return []
    ids, classes = boxes.id.cpu().numpy().astype(int), boxes.cls.cpu().numpy().astype(int)
    scores, corners = boxes.conf.cpu().numpy(), boxes.xyxy.cpu().numpy()
    return [(number, int(i), int(c), float(s), *map(float, b)) for i, c, s, b in zip(ids, classes, scores, corners)]


def box_table(rows):
    """All boxes of one video as a table. Scores are kept to 0.001 and corners to 0.1 pixel, as in the study."""
    table = pd.DataFrame(rows, columns=COLUMNS)
    for column in ["score"] + BOX:
        digits = 3 if column == "score" else 1
        single = np.round(table[column].to_numpy(dtype=np.float32), digits)
        table[column] = np.round(single.astype(np.float64), digits)
    return table.astype({"frame": int, "track": int, "class_id": int})


def largest_vehicle(model, image):
    """(class name, box) of the largest motor vehicle in a single image, or None if there is none."""
    result = model(image, verbose=False)[0]
    found = []
    for class_id, box in zip(result.boxes.cls.cpu().numpy().astype(int), result.boxes.xyxy.cpu().numpy()):
        name = result.names[int(class_id)]
        if is_motor_vehicle(name):
            found.append((float((box[2] - box[0]) * (box[3] - box[1])), name, tuple(float(v) for v in box)))
    return max(found)[1:] if found else None
