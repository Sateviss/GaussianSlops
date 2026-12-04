"""Depth maps as pictures for the Viewer (bpy-free): near = warm, far = cool (turbo colours over the 1st–99th
percentile of inverse depth), no data = black, written as PNG with the standard library."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def turbo(t: np.ndarray) -> np.ndarray:
    """Google's Turbo colour map (polynomial fit), t in 0..1 → RGB in 0..1."""
    t = np.clip(t, 0.0, 1.0)
    r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
    g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
    b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
    return np.clip(np.stack([r, g, b], -1), 0.0, 1.0)


def colourise(d: np.ndarray, relative: bool) -> np.ndarray:
    """uint8 RGB of a depth map: metric depth (0 = no data) or relative inverse depth (larger = closer)."""
    d = np.asarray(d, np.float32)
    ok = np.isfinite(d) & (d > 0)
    inv = np.zeros_like(d)
    inv[ok] = d[ok] if relative else 1.0 / d[ok]
    if ok.any():
        lo, hi = np.percentile(inv[ok], [1, 99])
        t = (inv - lo) / max(hi - lo, 1e-12)
    else:
        t = inv
    rgb = (turbo(t) * 255).round().astype(np.uint8)
    rgb[~ok] = 0
    return rgb


def write_png(path: Path, rgb: np.ndarray) -> None:
    """8-bit RGB PNG (no compression tuning: previews only)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 3)) + chunk(b"IEND", b""))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(png)
