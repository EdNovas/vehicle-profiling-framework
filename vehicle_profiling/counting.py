"""Counting the motor vehicles of a traffic camera video (Section 2.5 of the paper).

One vehicle can receive several track numbers, so counting the numbers gives too many vehicles. Five steps correct
this. Steps 1 and 2 are settings of the detector and of ByteTrack (see detection.py). This module does the others,
after the whole video was tracked:

    3. a short second track on a vehicle that already has a longer track is removed;
    4. a track that ends and a track that starts soon after near the predicted position are joined;
    5. a motor-vehicle track is counted only if it has a box in at least 30 frames.
"""
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from .detection import BOX, is_motor_vehicle, read_frames
from .mfcr import final_class

# Step 3: a track of at most 10 frames is a second track if its box largely overlaps the box of a longer track in
# more than half of its frames (IoU of at least 0.5, or at least 70% of the box inside the other box).
SHORT_TRACK_FRAMES = 10
OVERLAP_IOU = 0.5
OVERLAP_INSIDE = 0.7

# Step 4: limits for joining two tracks.
JOIN_SECONDS = 2.0                 # longest time between the end of one track and the start of the next
JOIN_DISTANCE = 1.0                # distance to the predicted position, in diagonals of the last box
JOIN_AREA_FACTOR = 2.0             # the box areas differ by less than this factor
JOIN_COLOR_CORRELATION = 0.3       # the color histograms correlate at least this much
PREDICTION_BOXES = 10              # the position is predicted from the last 10 boxes
COLOR_BOXES = 5                    # the colors come from the five largest boxes of a track ...
COLOR_MARGIN = 0.2                 # ... without the outer 20% on each side, which show mostly road
COLOR_MIN_PIXELS = 3

# Step 5
MIN_TRACK_FRAMES = 30


def count_vehicles(boxes, class_names, video_path, info, zone=None):
    """Counting steps 3 to 5 for the box table of one video.

    Returns the table of tracks with the column `counted`, and the box table after steps 3 and 4. With a zone (a list
    of [x, y] image points) a vehicle is counted only if the middle of the lower edge of its box was inside the zone.
    """
    boxes = remove_second_tracks(boxes)
    boxes = join_broken_tracks(boxes, class_names, video_path, info)
    tracks = track_table(boxes, class_names, info)
    tracks["counted"] = (tracks["vehicle_type"].map(is_motor_vehicle).astype(bool)
                         & (tracks["n_frames"] >= MIN_TRACK_FRAMES)
                         & tracks["track"].isin(_tracks_in_zone(boxes, zone)))
    return tracks, boxes


def track_table(boxes, class_names, info):
    """One row per track with its final class (MFCR) and its first frame, last frame and number of frames."""
    rows = []
    for track, b in boxes.sort_values("frame", kind="stable").groupby("track"):
        share = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) / (info.width * info.height)
        vehicle_type = class_names[final_class(b["class_id"], b["score"], share, len(class_names))]
        rows.append((track, vehicle_type, b["frame"].min(), b["frame"].max(), b["frame"].nunique()))
    return pd.DataFrame(rows, columns=["track", "vehicle_type", "first_frame", "last_frame", "n_frames"])


def _tracks_in_zone(boxes, zone):
    if zone is None:
        return boxes["track"].unique()
    polygon = np.asarray(zone, dtype=np.float32).reshape(-1, 1, 2)
    middle = (boxes["x1"] + boxes["x2"]) / 2
    inside = [cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0 for x, y in zip(middle, boxes["y2"])]
    return boxes.loc[inside, "track"].unique()


# ---------------------------------------------------------------------------------------------------------- step 3
def remove_second_tracks(boxes):
    """Remove the short tracks that lie on top of a longer track."""
    frames_of = boxes.groupby("track")["frame"].nunique()
    boxes_in = {frame: b for frame, b in boxes.groupby("frame")}
    second = []
    for track in frames_of.index[frames_of <= SHORT_TRACK_FRAMES]:
        hits = 0
        for row in boxes[boxes["track"] == track].itertuples():
            others = boxes_in[row.frame]
            longer = others[others["track"].map(frames_of) > frames_of[track]]
            hits += _largely_overlaps((row.x1, row.y1, row.x2, row.y2), longer[BOX].to_numpy())
        if hits > frames_of[track] / 2:
            second.append(track)
    return boxes[~boxes["track"].isin(second)]


def _largely_overlaps(box, others):
    """True if the box largely overlaps at least one of the other boxes."""
    width = np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0])
    height = np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1])
    shared = np.clip(width, 0, None) * np.clip(height, 0, None)
    own = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    other = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return bool(np.any((shared / (own + other - shared) >= OVERLAP_IOU) | (shared / own >= OVERLAP_INSIDE)))


# ---------------------------------------------------------------------------------------------------------- step 4
@dataclass
class _Piece:
    """Start and end of one track."""
    track: int
    first_frame: int
    last_frame: int
    first_center: np.ndarray
    last_center: np.ndarray
    velocity: np.ndarray           # pixels per frame at the end of the track
    first_area: float
    last_area: float
    last_diagonal: float


def join_broken_tracks(boxes, class_names, video_path, info):
    """Join motor-vehicle tracks that belong to one vehicle. The joined track keeps the number of the first one."""
    types = track_table(boxes, class_names, info)
    motor = types.loc[types["vehicle_type"].map(is_motor_vehicle).astype(bool), "track"]
    pairs = _possible_pairs(_pieces(boxes[boxes["track"].isin(motor)]), round(JOIN_SECONDS * info.fps))
    colors = _color_histograms(boxes, {track for pair in pairs for track in pair[2:]}, video_path)

    # The closest pair is joined first. Every track has at most one successor and one predecessor.
    followed, previous = set(), {}
    for _, _, earlier, later in sorted(pairs):
        if earlier in followed or later in previous or _colors_differ(colors.get(earlier), colors.get(later)):
            continue
        followed.add(earlier)
        previous[later] = earlier

    def first_of(track):
        while track in previous:
            track = previous[track]
        return track

    joined = boxes.assign(track=boxes["track"].map(first_of))
    return joined.sort_values(["frame", "track"], kind="stable").reset_index(drop=True)


def _pieces(boxes):
    pieces = []
    for track, b in boxes.sort_values("frame", kind="stable").groupby("track"):
        frames, corners = b["frame"].to_numpy(), b[BOX].to_numpy()
        centers = (corners[:, :2] + corners[:, 2:]) / 2
        sizes = corners[:, 2:] - corners[:, :2]
        velocity = np.zeros(2)
        if len(frames) >= 2:       # straight line through the last positions
            t, p = frames[-PREDICTION_BOXES:], centers[-PREDICTION_BOXES:]
            velocity = np.array([np.polyfit(t, p[:, 0], 1)[0], np.polyfit(t, p[:, 1], 1)[0]])
        pieces.append(_Piece(track=int(track), first_frame=int(frames[0]), last_frame=int(frames[-1]),
                             first_center=centers[0], last_center=centers[-1], velocity=velocity,
                             first_area=float(np.prod(sizes[0])), last_area=float(np.prod(sizes[-1])),
                             last_diagonal=float(np.hypot(*sizes[-1]))))
    return pieces


def _possible_pairs(pieces, max_gap):
    """(distance, gap in frames, earlier track, later track) of all pairs inside the limits of step 4."""
    starts = np.array([p.first_frame for p in pieces])
    pairs = []
    for a in pieces:
        for k in np.flatnonzero((starts > a.last_frame) & (starts <= a.last_frame + max_gap)):
            b = pieces[k]
            gap = b.first_frame - a.last_frame
            predicted = a.last_center + a.velocity * gap
            distance = float(np.hypot(*(b.first_center - predicted)) / max(a.last_diagonal, 1e-9))
            factor = max(a.last_area, b.first_area) / max(min(a.last_area, b.first_area), 1e-9)
            if distance <= JOIN_DISTANCE and factor < JOIN_AREA_FACTOR:
                pairs.append((distance, gap, a.track, b.track))
    return pairs


def _color_histograms(boxes, tracks, video_path):
    """Mean color histogram of each given track, from a second look at the frames with its largest boxes."""
    wanted = defaultdict(list)
    for track, b in boxes[boxes["track"].isin(tracks)].groupby("track"):
        b = b.assign(area=(b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
        for row in b.sort_values(["area", "frame"], ascending=[False, True]).head(COLOR_BOXES).itertuples():
            wanted[row.frame].append((track, (row.x1, row.y1, row.x2, row.y2)))
    found = defaultdict(list)
    for number, image in read_frames(video_path, limit=max(wanted, default=-1) + 1):
        for track, box in wanted.pop(number, ()):
            histogram = _histogram(image, box)
            if histogram is not None:
                found[track].append(histogram)
    if wanted:
        raise RuntimeError(f"{video_path}: the video ended early when it was read a second time")
    means = {track: np.mean(histograms, axis=0) for track, histograms in found.items()}
    return {track: mean / mean.sum() for track, mean in means.items()}


def _histogram(image, box):
    height, width = image.shape[:2]
    x1, x2 = np.clip([box[0], box[2]], 0, width)
    y1, y2 = np.clip([box[1], box[3]], 0, height)
    dx, dy = COLOR_MARGIN * (x2 - x1), COLOR_MARGIN * (y2 - y1)
    middle = image[round(y1 + dy):round(y2 - dy), round(x1 + dx):round(x2 - dx)]
    if min(middle.shape[:2]) < COLOR_MIN_PIXELS:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(middle), cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    return histogram / histogram.sum()


def _colors_differ(a, b):
    """True if both tracks have a histogram and the two do not match. Without a histogram the colors decide nothing."""
    if a is None or b is None:
        return False
    return cv2.compareHist(a.reshape(-1), b.reshape(-1), cv2.HISTCMP_CORREL) < JOIN_COLOR_CORRELATION
