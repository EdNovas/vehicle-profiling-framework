"""Optional speed estimation with a bird's-eye view of the road (Section 2.5 of the paper).

Four points on the road are chosen manually in the image and mapped to a rectangle of known size (homography). The
position of a vehicle is the middle of the lower edge of its box. If the real size of the rectangle is not well
known, the distances can be scaled with the known wheelbases of some vehicles of the same video.
"""
import cv2
import numpy as np

MAX_FRAMES_APART = 5               # two positions of one speed value are at most five frames apart
SMOOTHING = 0.9                    # weight of the previous smoothed speed (exponential moving average)


class RoadPlane:
    """Maps image pixels to meters on a flat road.

    image_points: the four corners in the image, in the order far left, far right, near right, near left
    width_m: distance on the road between the left and the right points
    length_m: distance on the road between the far and the near points
    """

    def __init__(self, image_points, width_m, length_m):
        points = np.float32(image_points)
        if points.shape != (4, 2) or not cv2.isContourConvex(points) or cv2.contourArea(points, oriented=True) <= 0:
            raise ValueError("the four points must be given in the order far left, far right, near right, near left")
        corners = np.float32([[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]])
        self.matrix = cv2.getPerspectiveTransform(points, corners)
        if self.matrix[2] @ [*points[0], 1] < 0:      # the sign is free; project() needs it positive on the road
            self.matrix = -self.matrix
        self.scale = 1.0

    def project(self, points):
        """Positions in meters, one row per image point. Points above the horizon of the road give NaN."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        x, y, s = self.matrix @ np.column_stack([points, np.ones(len(points))]).T
        s = np.where(s > 1e-9, s, np.nan)
        return self.scale * np.column_stack([x / s, y / s])

    def use_wheelbases(self, marks):
        """Set the distance scale from wheels that were marked manually in the video.

        marks: table with the columns vehicle, front_x, front_y, rear_x, rear_y (where the front and the rear wheel
        touch the road, in pixels) and wheelbase_cm (from the Canadian Vehicle Specifications), one row per marked
        frame. The scale is the median over the vehicles of (known wheelbase / projected distance of the wheels).
        """
        self.scale = 1.0
        wheels = self.project(marks[["front_x", "front_y"]]) - self.project(marks[["rear_x", "rear_y"]])
        ratio = marks["wheelbase_cm"] / 100 / np.hypot(wheels[:, 0], wheels[:, 1])
        self.scale = float(ratio.groupby(marks["vehicle"]).mean().median())
        return self.scale


def raw_speeds(frames, positions, fps):
    """Speed in km/h at each position of one track; the first two positions and positions after a gap give NaN."""
    frames, positions = np.asarray(frames), np.asarray(positions, dtype=float)
    speeds = np.full(len(frames), np.nan)
    for i in range(2, len(frames)):
        k = np.searchsorted(frames, frames[i] - MAX_FRAMES_APART)     # earliest position at most five frames before
        if k < i:
            seconds = (frames[i] - frames[k]) / fps
            speeds[i] = 3.6 * np.hypot(*(positions[i] - positions[k])) / seconds
    return speeds


def smooth(speeds):
    """Exponential moving average: 0.9 of the previous smoothed speed plus 0.1 of the new speed."""
    smoothed, value = [], np.nan
    for speed in speeds:
        if not np.isnan(speed):
            value = speed if np.isnan(value) else SMOOTHING * value + (1 - SMOOTHING) * speed
        smoothed.append(value)
    return np.array(smoothed)


def track_speeds(boxes, plane, fps):
    """{track: median of the smoothed speeds in km/h} for a box table. Tracks without any speed are left out."""
    result = {}
    for track, b in boxes.sort_values("frame", kind="stable").groupby("track"):
        feet = np.column_stack([(b["x1"] + b["x2"]) / 2, b["y2"]])
        smoothed = smooth(raw_speeds(b["frame"].to_numpy(), plane.project(feet), fps))
        if not np.isnan(smoothed).all():
            result[int(track)] = float(np.nanmedian(smoothed))
    return result
