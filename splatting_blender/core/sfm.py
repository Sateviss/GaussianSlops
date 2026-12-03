"""Sparse-reconstruction helpers without bpy (BLENDER_PLAN.md §7 Sparse reconstruction, §9 lessons).

Ref: notebooks/01 `equiv_35mm`, the feature and matching cells' checks.
"""

from __future__ import annotations

import math

import numpy as np

CAMERA_MODELS = ["SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"]
GLOBAL_MAPPER_ABOVE = 1000  # images: COLMAP's CPU BA switches to an iterative solver and the incremental mapper crawls


def equiv_35mm(f_px: float, width: int, height: int) -> float:
    """35 mm-equivalent focal length (diagonal convention, as phones and EXIF state it)."""
    return f_px * math.hypot(36, 24) / math.hypot(width, height)


def focal_text(factor: float, width: int | None, height: int | None) -> str:
    """"f 0.67 × long side = 1286 px (26 mm eq.)", or the automatic start when factor is 0."""
    if factor <= 0:
        return "start focal automatic (photos: EXIF, video: 1.2 × long side)"
    if not width or not height:
        return f"f {factor:.3f} × long side"
    f = factor * max(width, height)
    return f"f {factor:.3f} × long side = {f:.0f} px ({equiv_35mm(f, width, height):.0f} mm eq.)"


def overlap_seconds(times, overlap: int) -> float | None:
    """Footage spanned by `overlap` consecutive frames (median spacing × overlap); None without times."""
    t = np.asarray([x for x in (times or []) if x is not None], np.float64)
    if len(t) < 2:
        return None
    return float(np.median(np.diff(np.sort(t)))) * overlap


def outside_box(xyz: np.ndarray, centres: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Distance outside the box of the camera centres' lo–hi percentiles (never min/max: a few frames of the
    global mapper land far away)."""
    b0, b1 = np.percentile(centres, [lo, hi], axis=0)
    return np.linalg.norm(np.maximum(np.maximum(b0 - xyz, xyz - b1), 0), axis=1)
