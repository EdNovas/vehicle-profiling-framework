"""Local masking of plates, faces and windshields before a picture may go to a cloud model.

Everything in this module runs on this computer. The result is a MaskedImage, and the cloud backend in vlm.py accepts
nothing else. A picture is masked in five steps:

    1. two detectors look for license plates and two for faces. A box is confirmed if both of them find it or if the
       main one is sure. Boxes that are not confirmed count as well, unless they cover more than 4% of the picture,
       because the front of a car with its lamps is sometimes taken for a large face;
    2. the boxes of the same plate or face are joined, so that all of them are covered;
    3. the box is made a little larger and filled with black (a blur can sometimes be reversed);
    4. in front views, only the lower 55% of the vehicle's box is kept, which leaves the windshield out;
    5. the pixels are encoded as a new JPEG, so that no metadata of the original file (EXIF, GPS) is left.

With the optional third detector, only confirmed boxes count (two detectors agree, or the main one is sure).

If a model file is missing or a step fails, a MaskingError is raised and there is no picture to send. The detectors
can still miss a plate or a face, so please look at the masked pictures before you send them.
"""
import hashlib
from dataclasses import InitVar, dataclass
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .crops import MARGIN, touches_lower_edge
from .detection import load_yolo

AGREE_IOU = 0.3                    # boxes of two detectors that overlap at least this much show the same object
SURE_ALONE = {"plate": ("plate model", 0.5), "face": ("face model", 0.8)}     # main detector, and when it is sure
MAX_UNCONFIRMED = 0.04             # largest box that counts without confirmation, as a share of the picture
PADDING = {"plate": 0.08, "face": 0.15}     # added on each side, as a share of the width and height of the box
FRONT_SHARE = 0.55                 # share of the vehicle's box that is kept in front views, from the lower edge up
MAX_SIDE = 800                     # longest side of the final picture in pixels
JPEG_QUALITY = 85


class MaskingError(RuntimeError):
    """The picture could not be masked, so it must not leave this computer."""


_MASKER_ONLY = object()


@dataclass(frozen=True)
class MaskedImage:
    """A masked picture. Only Masker.mask can make one, and it cannot be changed afterwards."""
    made_by: InitVar[object]
    jpeg: bytes
    boxes: tuple                   # (kind, x0, y0, x1, y1) of every black box, in pixels of this picture

    def __post_init__(self, made_by):
        if made_by is not _MASKER_ONLY:
            raise TypeError("a MaskedImage can only be made by Masker.mask")

    @property
    def fingerprint(self):
        return hashlib.sha256(self.jpeg).hexdigest()


class Masker:
    """Masks pictures with detectors that run on this computer.

    view                'front' (the windshield is cut away) or 'rear'
    plate_model         ONNX plate detector of open-image-models
    face_model          ONNX face detector YuNet
    open_images_model   YOLOv8 weights trained on Open Images V7, the second detector for plates and faces
    urban_anonymizer    optional ONNX file of UrbanAnonymizer, the third detector (non-commercial license)
    glass_model         optional YOLO segmentation weights for car parts; if given, all car glass is masked too
    """

    def __init__(self, view, plate_model, face_model, open_images_model, urban_anonymizer=None, glass_model=None):
        if view not in ("front", "rear"):
            raise ValueError(f"the view must be 'front' or 'rear', not {view!r}")
        files = {"plate_model": plate_model, "face_model": face_model, "open_images_model": open_images_model}
        files.update({k: v for k, v in (("urban_anonymizer", urban_anonymizer), ("glass_model", glass_model)) if v})
        missing = [f"{name} ({path})" for name, path in files.items() if not path or not Path(path).is_file()]
        if missing:
            raise MaskingError("the masking cannot run, so no picture may be sent to a cloud model. Missing model "
                               "files: " + ", ".join(missing))
        self.view = view
        # Two detectors often disagree on small plates and faces, so without the third one small boxes always count.
        self._max_unconfirmed = 0.0 if urban_anonymizer else MAX_UNCONFIRMED
        try:
            self._detectors = [_PlateModel(plate_model), _FaceModel(face_model), _OpenImagesModel(open_images_model)]
            if urban_anonymizer:
                self._detectors.append(_UrbanAnonymizer(urban_anonymizer))
            self._glass = _GlassModel(glass_model) if glass_model else None
            blank = np.zeros((320, 320, 3), np.uint8)      # every model runs once, so a broken file is noticed here
            self.find(blank)
            if self._glass:
                self._glass(blank)
        except Exception as error:
            raise MaskingError("a masking model cannot be used, so no picture may be sent to a cloud model: "
                               f"{error}") from error

    def find(self, image):
        """[(kind, box)] of the plates and faces in a picture, before the boxes are made larger."""
        candidates = [c for detector in self._detectors for c in detector(image)]
        largest = self._max_unconfirmed * image.shape[0] * image.shape[1]
        found = []
        for kind in ("plate", "face"):
            for group in _same_object([c for c in candidates if c.kind == kind]):
                corners = np.array([c.box for c in group], dtype=float)
                x0, y0, x1, y1 = box = (*corners[:, :2].min(axis=0), *corners[:, 2:].max(axis=0))
                if _confirmed(group) or (x1 - x0) * (y1 - y0) <= largest:
                    found.append((kind, box))
        return found

    def mask(self, image, vehicle_box=None):
        """MaskedImage of a picture (BGR array). A front view needs the box of its vehicle (x1, y1, x2, y2)."""
        picture = image.copy()
        boxes = [(kind, *_enlarged(box, PADDING[kind], image.shape)) for kind, box in self.find(image)]
        _fill_black(picture, boxes)
        if self._glass:
            picture[self._glass(image)] = 0
        if self.view == "front":
            picture, boxes = _lower_part(picture, boxes, vehicle_box)
        picture, boxes = shrink(picture, boxes)
        _fill_black(picture, boxes)
        return MaskedImage(_MASKER_ONLY, to_jpeg(picture), tuple(boxes))


# ------------------------------------------------------------------------------------------------------- pictures
def shrink(picture, boxes=()):
    """The picture with a longest side of at most MAX_SIDE pixels, and the boxes at the new scale."""
    height, width = picture.shape[:2]
    scale = min(1.0, MAX_SIDE / max(height, width))
    if scale == 1.0:
        return picture, list(boxes)
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    sx, sy = size[0] / width, size[1] / height
    scaled = [(kind, int(x0 * sx), int(y0 * sy), int(np.ceil(x1 * sx)), int(np.ceil(y1 * sy)))
              for kind, x0, y0, x1, y1 in boxes]
    return cv2.resize(picture, size), scaled


def to_jpeg(picture):
    """New JPEG file from the pixels alone. It holds no metadata of the original picture."""
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise MaskingError("the picture could not be encoded")
    return data.tobytes()


def _enlarged(box, padding, shape):
    """The box with its padding in whole pixels, inside the picture."""
    x0, y0, x1, y1 = (float(v) for v in box)
    dx, dy = padding * (x1 - x0), padding * (y1 - y0)
    return (int(max(0, x0 - dx)), int(max(0, y0 - dy)),
            int(min(shape[1], x1 + dx + 1)), int(min(shape[0], y1 + dy + 1)))


def _fill_black(picture, boxes):
    for _, x0, y0, x1, y1 in boxes:
        picture[y0:y1, x0:x1] = 0


def _lower_part(picture, boxes, vehicle_box):
    """The lower 55% of the vehicle's box, with a margin on the other three sides."""
    if vehicle_box is None:
        raise MaskingError("no vehicle was found in this front view, so the windshield cannot be cut away")
    if touches_lower_edge(vehicle_box, picture.shape):
        raise MaskingError("the vehicle touches the lower edge of the picture. It may be cut off there, and then the "
                           "windshield could be in the lower part of its box")
    x1, y1, x2, y2 = vehicle_box
    left, right = max(0, int(x1) - MARGIN), min(picture.shape[1], int(x2) + MARGIN)
    top, bottom = max(0, round(y1 + (1 - FRONT_SHARE) * (y2 - y1))), min(picture.shape[0], int(y2) + MARGIN)
    if right <= left or bottom <= top:
        raise MaskingError("the box of the vehicle lies outside the picture")
    inside = []
    for kind, a, b, c, d in boxes:
        box = (max(a, left) - left, max(b, top) - top, min(c, right) - left, min(d, bottom) - top)
        if box[2] > box[0] and box[3] > box[1]:
            inside.append((kind, *box))
    return picture[top:bottom, left:right].copy(), inside


# ------------------------------------------------------------------------------------------------ which boxes count
class Candidate(NamedTuple):
    kind: str                      # 'plate' or 'face'
    detector: str
    box: tuple
    score: float


def _iou(a, b):
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def _same_object(candidates):
    """Groups of boxes that different detectors found at the same place."""
    groups = []
    for c in candidates:
        linked = [g for g in groups if any(c.detector != m.detector and _iou(c.box, m.box) >= AGREE_IOU for m in g)]
        groups = [g for g in groups if not any(g is other for other in linked)]
        groups.append([c] + [m for g in linked for m in g])
    return groups


def _confirmed(group):
    main, limit = SURE_ALONE[group[0].kind]
    return len({c.detector for c in group}) >= 2 or any(c.detector == main and c.score >= limit for c in group)


# ------------------------------------------------------------------------------------------------------ detectors
def _onnx_session(path):
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    wanted = ("CUDAExecutionProvider", "CPUExecutionProvider")       # run on this computer only
    providers = [p for p in wanted if p in onnxruntime.get_available_providers()]
    return onnxruntime.InferenceSession(str(path), providers=providers)


def _as_input(image):
    """BGR picture -> RGB values from 0 to 1 in the order of the networks (1, 3, height, width)."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0


class _PlateModel:
    """Plate detector of open-image-models. The picture is fitted into a gray square of the input size."""
    MIN_SCORE = 0.15

    def __init__(self, path):
        self.session = _onnx_session(path)
        self.input = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[-1]

    def __call__(self, image):
        scale = self.size / max(image.shape[:2])
        height, width = (max(1, round(n * scale)) for n in image.shape[:2])
        top, left = (self.size - height) // 2, (self.size - width) // 2
        square = np.full((self.size, self.size, 3), 114, np.uint8)
        square[top:top + height, left:left + width] = cv2.resize(image, (width, height))
        rows = self.session.run(None, {self.input: _as_input(square)})[0]
        return [Candidate("plate", "plate model", ((x0 - left) / scale, (y0 - top) / scale,
                                                   (x1 - left) / scale, (y1 - top) / scale), float(score))
                for _, x0, y0, x1, y1, _, score in rows if score >= self.MIN_SCORE]


class _FaceModel:
    """Face detector YuNet, which is part of OpenCV."""
    MIN_SCORE = 0.3

    def __init__(self, path):
        self.model = cv2.FaceDetectorYN.create(str(path), "", (320, 320), self.MIN_SCORE, 0.3, 5000)

    def __call__(self, image):
        self.model.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.model.detect(image)
        return [Candidate("face", "face model", (f[0], f[1], f[0] + f[2], f[1] + f[3]), float(f[-1]))
                for f in (() if faces is None else faces)]


class _OpenImagesModel:
    """YOLOv8 trained on Open Images V7. Human heads count as faces."""
    MIN_SCORE = 0.05
    KINDS = {"Vehicle registration plate": "plate", "Human face": "face", "Human head": "face"}

    def __init__(self, path):
        self.model = load_yolo(path)
        self.kinds = {i: self.KINDS[name] for i, name in self.model.names.items() if name in self.KINDS}
        if len(self.kinds) != len(self.KINDS):
            raise MaskingError(f"{path} does not have the plate and face classes of Open Images V7")

    def __call__(self, image):
        found = self.model.predict(image, conf=self.MIN_SCORE, classes=list(self.kinds), imgsz=1280,
                                   verbose=False)[0].boxes
        return [Candidate(self.kinds[int(c)], "open images model", tuple(box), float(score)) for box, c, score in
                zip(found.xyxy.cpu().numpy(), found.cls.cpu().numpy(), found.conf.cpu().numpy())]


class _UrbanAnonymizer:
    """Plate and face detector UrbanAnonymizer (weights under CC BY-NC 4.0, no commercial use)."""
    MIN_SCORE = {"face": 0.25, "plate": 0.15}

    def __init__(self, path):
        self.session = _onnx_session(path)

    def __call__(self, image):
        size = np.array([[image.shape[1], image.shape[0]]], np.int64)
        labels, boxes, scores = self.session.run(None, {"images": _as_input(cv2.resize(image, (1408, 1408))),
                                                        "orig_target_sizes": size})
        found = [Candidate("face" if label == 0 else "plate", "urban anonymizer", tuple(box), float(score))
                 for label, box, score in zip(labels[0], boxes[0], scores[0])]
        return [c for c in found if c.score >= self.MIN_SCORE[c.kind]]


class _GlassModel:
    """Car glass from a car-parts segmentation model: front and rear glass, and the upper half of the doors."""

    def __init__(self, path):
        self.model = load_yolo(path)
        self.classes = {i: name for i, name in self.model.names.items() if name.endswith(("_glass", "_door"))}
        if not self.classes:
            raise MaskingError(f"{path} does not have classes for car glass and doors")

    def __call__(self, image):
        """Mask with True for every pixel that belongs to glass."""
        glass = np.zeros(image.shape[:2], np.uint8)
        result = self.model.predict(image, conf=0.15, imgsz=1024, classes=list(self.classes), verbose=False)[0]
        if result.masks is not None:
            for outline, c in zip(result.masks.xy, result.boxes.cls.cpu().numpy()):
                if len(outline) < 3:
                    continue
                part = np.zeros_like(glass)
                cv2.fillPoly(part, [outline.astype(np.int32)], 1)
                rows = np.flatnonzero(part.any(axis=1))
                if rows.size and self.classes[int(c)].endswith("_door"):
                    part[(rows[0] + rows[-1] + 1) // 2:] = 0
                glass |= part
        border = max(3, image.shape[1] // 100)
        return cv2.dilate(glass, np.ones((border, border), np.uint8)) > 0
