"""Response reliability metrics shared by the movie training code."""

import numpy as np
from scipy import ndimage

SMOOTH = 5


def smooth(x, k=SMOOTH, axis=0):
    return ndimage.uniform_filter1d(x, k, axis=axis, mode="nearest") if k > 1 else x


def split_half_ceiling(reps, k=SMOOTH):
    """reps (repeats, frames, cells) -> Spearman-Brown split-half r per cell."""
    a = smooth(reps[0::2].mean(0), k)
    b = smooth(reps[1::2].mean(0), k)
    a, b = a - a.mean(0), b - b.mean(0)
    r = (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-12)
    return np.clip(2 * r / (1 + r), -1, 1)
