"""Coordinate frames of geometric handles (BLENDER_PLAN.md §5, Coordinate frames).

Every Cameras / Points / Markers handle carries `coords`: {"root": <hash of the model it comes from>, "matrix":
4 × 4 similarity from the files' model coordinates to the handle's coordinates, "aligned": bool}. Align and Scale
change only the matrix, never the files; nodes that compute in the files' coordinates convert their results.
"""

from __future__ import annotations

import numpy as np

# An unaligned COLMAP model has no "up": shown turned so COLMAP's −Y (the first frames' up) is +Z (Rx(−90°)).
DISPLAY_UNALIGNED = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64)


def matrix(h: dict) -> np.ndarray:
    return np.asarray((h.get("coords") or {}).get("matrix", np.eye(4)), np.float64)


def root(h: dict) -> str | None:
    return (h.get("coords") or {}).get("root")


def scale_of(m: np.ndarray) -> float:
    """Uniform scale of a similarity matrix."""
    return float(np.cbrt(abs(np.linalg.det(m[:3, :3])))) or 1.0


def display(h: dict) -> np.ndarray:
    """Model coordinates of the files → where the Viewer draws them (Blender world)."""
    m = matrix(h)
    return m if (h.get("coords") or {}).get("aligned") else DISPLAY_UNALIGNED @ m


def rigid(origin, R) -> np.ndarray:
    """4 × 4 with columns R (x, y, z axes) at `origin`."""
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, origin
    return m


def with_coords(h: dict, m: np.ndarray, aligned: bool) -> dict:
    """The same data in new coordinates. Arrays measured on `h` still fit (`aliases`)."""
    out = {k: v for k, v in h.items() if k not in ("hash", "ready", "domain")}
    out["coords"] = dict(root=root(h), matrix=np.asarray(m, np.float64).tolist(), aligned=bool(aligned))
    out["aliases"] = [h.get("hash"), *h.get("aliases", [])]
    return out


def same_model(*handles) -> bool:
    roots = {root(h) for h in handles if h}
    return len(roots) <= 1
