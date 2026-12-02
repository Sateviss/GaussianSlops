"""Pick frames logic (light node, runs inside Blender with numpy). Ref: notebooks/01 `sample_frames`."""

from __future__ import annotations

import numpy as np


def time_mask(times: np.ndarray, start: float, end: float) -> np.ndarray:
    m = times >= start
    if end > 0:
        m &= times <= end
    return m


def sample_sharpest(times, scores, keep_fps: float, blur_ratio: float, window: int,
                    start: float = 0.0, end: float = 0.0):
    """A frame is blurry if its sharpness is below blur_ratio × the median of its `window` neighbours;
    from the remaining frames keep, for every 1/keep_fps-second tick, the one closest to the tick.
    Returns (non-blurry mask, kept frame indices)."""
    s, t = np.asarray(scores, np.float64), np.asarray(times, np.float64)
    if len(s) == 0:
        return np.zeros(0, bool), np.zeros(0, np.int64)
    window = max(1, int(window) | 1)  # odd
    padded = np.pad(s, window // 2, mode="edge")
    local = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    sharp = s >= blur_ratio * local
    tick = np.round(t * keep_fps).astype(np.int64)
    cand = np.flatnonzero(sharp & time_mask(t, start, end))
    if len(cand) == 0:
        return sharp, np.zeros(0, np.int64)
    order = cand[np.lexsort((np.abs(t[cand] - tick[cand] / keep_fps), tick[cand]))]
    _, first = np.unique(tick[order], return_index=True)
    return sharp, np.sort(order[first])


def sample_uniform(times, keep_fps: float, start: float = 0.0, end: float = 0.0):
    """Even time steps (4D shots): for every 1/keep_fps tick the frame closest to it, blur ignored."""
    t = np.asarray(times, np.float64)
    cand = np.flatnonzero(time_mask(t, start, end))
    if len(cand) == 0:
        return np.zeros(0, np.int64)
    tick = np.round(t[cand] * keep_fps).astype(np.int64)
    order = cand[np.lexsort((np.abs(t[cand] - tick / keep_fps), tick))]
    tick_sorted = np.round(t[order] * keep_fps).astype(np.int64)
    _, first = np.unique(tick_sorted, return_index=True)
    picked = order[first]
    # Only ticks that have a frame within half a source frame: no uneven step at the ends.
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    ok = np.abs(t[picked] - np.round(t[picked] * keep_fps) / keep_fps) <= 0.5 * step + 1e-9
    return np.sort(picked[ok])
