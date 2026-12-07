"""Feature preprocessing shared by data collection, training and live inference.

Keeping a single implementation here guarantees that features logged on the
local PC, features trained on in Colab and features fed to the TFLite model at
inference time are computed identically.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np


def calc_landmark_list(landmarks: Iterable, image_width: int,
                       image_height: int) -> List[List[int]]:
    """Convert normalised landmarks (objects with .x/.y) to pixel coordinates."""
    return [[min(int(lm.x * image_width), image_width - 1),
             min(int(lm.y * image_height), image_height - 1)]
            for lm in landmarks]


def calc_bounding_rect(landmark_list: Sequence[Sequence[int]]) -> List[int]:
    """Return [x1, y1, x2, y2] of the pixel landmarks (same as cv.boundingRect)."""
    pts = np.asarray(landmark_list, dtype=int)
    x, y = pts.min(axis=0)
    # cv.boundingRect is inclusive of the max pixel, hence the +1 on the extent.
    w, h = pts.max(axis=0) - pts.min(axis=0) + 1
    return [int(x), int(y), int(x + w), int(y + h)]


def pre_process_landmark(landmark_list: Sequence[Sequence[float]]) -> List[float]:
    """Wrist-relative, flattened, max-abs normalised landmark vector (42 values)."""
    pts = np.asarray(landmark_list, dtype=np.float64)
    rel = (pts - pts[0]).reshape(-1)
    max_value = np.max(np.abs(rel))
    if max_value == 0:
        return [0.0] * rel.size
    return (rel / max_value).tolist()


def pre_process_point_history(point_history: Sequence[Sequence[float]],
                              image_width: int, image_height: int) -> List[float]:
    """First-point-relative trajectory scaled by image size, flattened."""
    out: List[float] = []
    if len(point_history) == 0:
        return out
    base_x, base_y = point_history[0][0], point_history[0][1]
    for x, y in point_history:
        out.append((x - base_x) / image_width)
        out.append((y - base_y) / image_height)
    return out
