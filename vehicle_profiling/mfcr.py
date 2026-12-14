"""Multi-Frame Classification Refinement (MFCR), Section 2.6 of the paper.

The detector gives a vehicle a class in every frame, and this class can change along the track. MFCR takes a
weighted vote over all frames of the track:

    p = sum(w_k * p_k) / sum(w_k),    w_k = c_k * (1 + ALPHA * r_k)

p_k is 1 for the class given in frame k and 0 for all other classes, c_k is the confidence score of frame k, and r_k
is the area of the box divided by the area of the frame. A larger vehicle in the picture therefore counts more.
"""
import numpy as np

ALPHA = 1000.0


def class_shares(class_ids, scores, area_ratios, n_classes, alpha=ALPHA):
    """The vector p of one track: one value per class, with a sum of 1."""
    weights = np.asarray(scores, dtype=float) * (1.0 + alpha * np.asarray(area_ratios, dtype=float))
    if weights.size == 0 or weights.sum() <= 0:
        raise ValueError("MFCR needs at least one frame with a confidence score above 0")
    return np.bincount(np.asarray(class_ids, dtype=int), weights=weights, minlength=n_classes) / weights.sum()


def final_class(class_ids, scores, area_ratios, n_classes, alpha=ALPHA):
    """The class with the largest value in p, taken after the last frame of the track."""
    return int(np.argmax(class_shares(class_ids, scores, area_ratios, n_classes, alpha)))
