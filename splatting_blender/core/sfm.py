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


def capture_groups(names) -> list[tuple[str, int, int]]:
    """(capture id, start, end) of each capture's run of frames in name-sorted camera names `<capture>/<frame>`
    (sorted names keep a capture's frames together)."""
    out = []
    for k, name in enumerate(names):
        cap = str(name).rsplit("/", 1)[0]
        if out and out[-1][0] == cap:
            out[-1] = (cap, out[-1][1], k + 1)
        else:
            out.append((cap, k, k + 1))
    return out


def scene_size(centres: np.ndarray) -> float:
    """Largest side of the camera centres' 1st–99th percentile box (a few far-off frames don't count)."""
    if len(centres) < 2:
        return 1.0
    lo, hi = np.percentile(centres, [1, 99], axis=0)
    return float((hi - lo).max()) or 1.0


def camera_jumps(centres: np.ndarray, groups: list[tuple[str, int, int]], ordered: set[str],
                 window: int = 10) -> np.ndarray:
    """Per camera, as a share of the scene size: in an ordered capture (video), the distance from the median
    centre of the `window` frames on each side; elsewhere (photos) the distance outside the 1st–99th percentile
    box of all centres (notebook 01 §6c)."""
    size = scene_size(centres)
    jump = np.zeros(len(centres))
    for cap, a, b in groups:
        c = centres[a:b]
        if cap not in ordered:
            jump[a:b] = outside_box(c, centres) / size
            continue
        for j in range(len(c)):
            nb = np.r_[max(0, j - window):j, j + 1:min(len(c), j + window + 1)]
            if len(nb):
                jump[a + j] = np.linalg.norm(c[j] - np.median(c[nb], axis=0)) / size
    return jump
