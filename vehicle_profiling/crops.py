"""The best pictures of each tracked vehicle in a street-level video (Section 2.1; settings in the supplement).

The crops are kept in memory only. They are not masked yet, so this module never writes them to disk.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

MARGIN = 10                        # pixels added around the box
MIN_AREA_SHARE = 0.025             # the box must cover at least 2.5% of the frame
CROPS_PER_TRACK = 3
SAME_SIZE = 0.2                    # crops whose box areas differ by less than 20% count as the same view
EDGE = 3                           # a box that ends less than 3 pixels from the edge of the picture touches it


@dataclass(eq=False)
class Crop:
    image: np.ndarray
    vehicle_box: tuple             # the box of the vehicle inside this image
    area_share: float              # area of the box divided by the area of the frame
    frame: int


def cut_out(image, box):
    """(part of the image with this box and a margin, position of the box in this part)."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    left, top = max(0, x1 - MARGIN), max(0, y1 - MARGIN)
    part = image[top:min(height, y2 + MARGIN), left:min(width, x2 + MARGIN)].copy()
    return part, (x1 - left, y1 - top, x2 - left, y2 - top)


def touches_lower_edge(box, shape):
    """True if the lower part of the vehicle may be cut off by the edge of the picture."""
    return shape[0] - int(box[3]) < EDGE


class CropBank:
    """Collects up to three crops per track, with boxes of different sizes and the largest first.

    skip_cut_off: leave out boxes that touch the lower edge of the frame. Front views need this, because the masking
    finds the windshield from the complete box of the vehicle.
    """

    def __init__(self, skip_cut_off=False):
        self.skip_cut_off = skip_cut_off
        self._crops = defaultdict(list)

    def add(self, track, frame, image, box):
        height, width = image.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in box)
        share = (x2 - x1) * (y2 - y1) / (width * height)
        if share < MIN_AREA_SHARE or (self.skip_cut_off and touches_lower_edge(box, image.shape)):
            return
        crops = self._crops[track]
        replaced = next((c for c in crops if abs(c.area_share - share) < SAME_SIZE * share), None)
        if replaced is None and len(crops) == CROPS_PER_TRACK:
            replaced = crops[-1]
        if replaced is not None:
            if share <= replaced.area_share:
                return
            crops.remove(replaced)
        crops.append(Crop(*cut_out(image, box), share, frame))
        crops.sort(key=lambda c: c.area_share, reverse=True)

    def crops(self, track):
        return list(self._crops.get(track, ()))
