"""Frame picking (bpy-free, numpy). Ref: notebooks/01 `sample_frames`.

The notebooks' "sharpest frame per interval" is two steps here, so the blur test is built from nodes:
`rolling` (Rolling Statistic node: the local median of the sharpness) feeds math nodes that decide which frames
are sharp enough (a Selection), and `pick` (Pick Frames) keeps one selected frame per 1/fps interval.
`sample_sharpest` / `sample_uniform` combine them as the notebooks did.
"""

from __future__ import annotations

import numpy as np

ROLLING = {"MEDIAN": np.median, "MEAN": np.mean, "MIN": np.min, "MAX": np.max}


def rolling(values, window: int, op: str = "MEDIAN") -> np.ndarray:
    """`op` over the `window` values centred on each one (window made odd; the ends repeat the edge value)."""
    v = np.asarray(values, np.float64)
    if len(v) == 0:
        return v
    window = max(1, int(window) | 1)
    padded = np.pad(v, window // 2, mode="edge")
    return ROLLING[op](np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)


def time_mask(times: np.ndarray, start: float, end: float) -> np.ndarray:
    m = times >= start
    if end > 0:
        m &= times <= end
    return m


def pick(times, keep_fps: float, selection=None, start: float = 0.0, end: float = 0.0, even: bool = False):
    """Indices of the kept frames: for every 1/keep_fps-second tick, the selected frame closest to the tick.
    even=False: any selected frame within the tick's interval may stand in (static scenes: skip blurry ones).
    even=True: only a frame within half a source frame of the tick (even time steps, 4D shots); ticks without
    one are left out."""
    t = np.asarray(times, np.float64)
    ok = time_mask(t, start, end)
    if selection is not None:
        ok &= np.asarray(selection).astype(bool)
    cand = np.flatnonzero(ok)
    if len(cand) == 0:
        return np.zeros(0, np.int64)
    tick = np.round(t[cand] * keep_fps).astype(np.int64)
    order = cand[np.lexsort((np.abs(t[cand] - tick / keep_fps), tick))]
    _, first = np.unique(np.round(t[order] * keep_fps).astype(np.int64), return_index=True)
    picked = order[first]
    if even:
        step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        picked = picked[np.abs(t[picked] - np.round(t[picked] * keep_fps) / keep_fps) <= 0.5 * step + 1e-9]
    return np.sort(picked)


def sample_sharpest(times, scores, keep_fps: float, blur_ratio: float, window: int,
                    start: float = 0.0, end: float = 0.0):
    """The notebooks' picking: a frame is blurry if its sharpness is below blur_ratio × the median of its
    `window` neighbours; from the rest keep, per tick, the frame closest to it. Returns (sharp mask, indices)."""
    s = np.asarray(scores, np.float64)
    sharp = s >= blur_ratio * rolling(s, window, "MEDIAN")
    return sharp, pick(times, keep_fps, sharp, start, end)


def sample_uniform(times, keep_fps: float, start: float = 0.0, end: float = 0.0):
    """Even time steps (4D shots): for every 1/keep_fps tick the frame at it, blur ignored."""
    return pick(times, keep_fps, None, start, end, even=True)


def transformed_size(w: int, h: int, s: dict) -> tuple[int, int]:
    """Size of a w×h frame after Transform Frames' settings `s` (crop, then flip, rotate, scale). The worker
    computes the same (its `transform_image`)."""
    w2 = w - round(w * s["crop_left"]) - round(w * s["crop_right"])
    h2 = h - round(h * s["crop_top"]) - round(h * s["crop_bottom"])
    if s["rotate"] in ("CW90", "CCW90"):
        w2, h2 = h2, w2
    k = s["scale"]
    return (max(1, round(w2 * k)), max(1, round(h2 * k))) if k != 1 else (w2, h2)


def resize_geometry(w: int, h: int, s: dict) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Resize Frames' plan for a w×h frame: (scale, size after scaling, centred crop box x, y, width, height).
    LONG_SIDE scales the long side to `long_side`; SIZE fits `width`×`height` (turned to the frame's orientation
    with `match_orientation`), covering it and cropping the overflow with `crop`, else fitting inside.
    `no_enlarge` caps the scale at 1. The worker computes the same (its `resize_geometry`)."""
    if s.get("mode", "LONG_SIDE") == "LONG_SIDE":
        k = s["long_side"] / max(w, h)
        tw = th = None
    else:
        tw, th = s["width"], s["height"]
        if s.get("match_orientation", True) and (h > w) != (th > tw) and h != w and th != tw:
            tw, th = th, tw
        k = max(tw / w, th / h) if s.get("crop", True) else min(tw / w, th / h)
    if s.get("no_enlarge", True):
        k = min(k, 1.0)
    sw, sh = max(1, round(w * k)), max(1, round(h * k))
    ow, oh = (min(sw, tw), min(sh, th)) if tw and s.get("crop", True) else (sw, sh)
    return k, (sw, sh), ((sw - ow) // 2, (sh - oh) // 2, ow, oh)
