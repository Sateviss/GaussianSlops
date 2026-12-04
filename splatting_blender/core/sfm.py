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


def auto_upright(world_from_cam: np.ndarray, xyz: np.ndarray):
    """First guess for an upright frame (notebook 01 `auto_upright`): phones are held upright, so the cameras'
    image-down axes average to gravity; the average viewing direction made horizontal is +y. Origin: horizontal
    median of `xyz` at floor height (2nd percentile along up). Returns (origin, R with columns x, y, z = up)."""
    up = -world_from_cam[:, :, 1].mean(0)
    up /= np.linalg.norm(up)
    fwd = world_from_cam[:, :, 2].mean(0)
    fwd -= fwd.dot(up) * up
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 1.0, 0.0])
    y = fwd / np.linalg.norm(fwd)
    R = np.column_stack([np.cross(y, up), y, up])
    height = xyz @ up
    origin = np.median(xyz, axis=0)
    origin = origin + (np.percentile(height, 2) - origin @ up) * up
    return origin, R


def tag_frame(quads, up_hint=None):
    """Origin and axes from marker corner quads (4 × 3 each: top-left, top-right, bottom-right, bottom-left),
    notebook 01 `tag_frame`. One marker: its own frame, x along its top edge, y towards its top, z out of its
    printed face. Several: z = normal of the plane through all corners (SVD), on the side the faces point to (if
    they face sideways, the side of `up_hint`); x = the markers' average top edge in that plane.
    Returns (origin = mean marker centre, R with columns x, y, z, farthest corner's distance from the plane)."""
    quads = [np.asarray(q, float) for q in quads]
    tops = [(c[1] - c[0]) + (c[2] - c[3]) for c in quads]
    ups = [(c[0] - c[3]) + (c[1] - c[2]) for c in quads]
    faces = [np.cross(t, u) for t, u in zip(tops, ups)]
    pts = np.vstack(quads)
    origin = np.mean([c.mean(0) for c in quads], axis=0)
    if len(quads) == 1:
        z = faces[0]
    else:
        z = np.linalg.svd(pts - pts.mean(0))[2][2]
        side = z @ np.mean([f / np.linalg.norm(f) for f in faces], axis=0)
        if abs(side) < 0.5 and up_hint is not None:
            side = z @ np.asarray(up_hint, float)
        z = z if side >= 0 else -z
    z = z / np.linalg.norm(z)
    x = np.sum([t / np.linalg.norm(t) for t in tops], axis=0)
    x -= (x @ z) * z
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    return origin, np.column_stack([x, np.cross(z, x), z]), float(np.abs((pts - origin) @ z).max())


def marker_sides(corners: np.ndarray) -> np.ndarray:
    """Side lengths (m × 4) of marker quads (m × 4 × 3)."""
    return np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)


def parse_ids(text: str) -> list[int]:
    """"3, 7 12" → [3, 7, 12]."""
    return [int(t) for t in text.replace(",", " ").split() if t.strip().lstrip("-").isdigit()]


def select_frames(names, selection=None, captures=(), every: int = 1, offset: int = 0,
                  invert: bool = False) -> np.ndarray:
    """Filter Cameras' rule over name-sorted frames `<capture>/<frame>`: the Selection (or all), only the listed
    captures (none listed: all), every N-th frame of each capture starting at `offset`; `invert` flips the result
    (e.g. every 8th inverted = the training frames when every 8th is held out). Raises ValueError for an unknown
    capture."""
    n = len(names)
    keep = np.ones(n, bool) if selection is None else np.asarray(selection, bool).copy()
    groups = capture_groups(names)
    if captures:
        have = {c for c, _s, _e in groups}
        unknown = [c for c in captures if c not in have]
        if unknown:
            raise ValueError(f"no capture {', '.join(unknown)} (have {', '.join(sorted(have))})")
        in_caps = np.zeros(n, bool)
        for c, s, e in groups:
            in_caps[s:e] = c in captures
        keep &= in_caps
    if every > 1:
        nth = np.zeros(n, bool)
        for _c, s, e in groups:
            nth[s:e] = (np.arange(e - s) - offset) % every == 0
        keep &= nth
    return ~keep if invert else keep


def parse_ranges(text: str) -> list[int]:
    """"12, 40-43 7" → [7, 12, 40, 41, 42, 43] (sorted, unique). Raises ValueError on anything else."""
    out = set()
    for tok in text.replace(",", " ").split():
        a, sep, b = tok.partition("-")
        if not a.isdigit() or (sep and not b.isdigit()):
            raise ValueError(f"not a number or range: {tok!r}")
        lo, hi = int(a), int(b) if sep else int(a)
        out.update(range(min(lo, hi), max(lo, hi) + 1))
    return sorted(out)


def format_ranges(numbers) -> str:
    """[7, 12, 40, 41, 42, 43] → "7, 12, 40-43"."""
    nums = sorted(set(int(n) for n in numbers))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ", ".join(parts)
