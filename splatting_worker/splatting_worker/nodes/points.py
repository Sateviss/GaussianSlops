"""Point measures (BLENDER_PLAN.md §7, Measures and filters): Point Metrics.

Ported from notebooks/01_video_to_sparse.py: `point_metrics`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..runtime import Job, JobError, node


def points_keep(h: dict) -> np.ndarray | None:
    """Filter Points' kept-point mask over the points file (None: every point)."""
    k = h.get("keep")
    if not k:
        return None
    g = k["groups"][0]
    with np.load(Path(k.get("bake_dir") or "") / g["file"]) as z:
        return z[g.get("key", "values")].astype(bool)


def triangulation_angles(rays: np.ndarray, track_len: np.ndarray) -> np.ndarray:
    """Largest angle (°) between any two unit rays of each track (rays concatenated, `track_len` per point)."""
    out = np.zeros(len(track_len))
    off = np.concatenate([[0], np.cumsum(track_len)])
    for k, (a, b) in enumerate(zip(off[:-1], off[1:])):
        if b - a > 1:
            r = rays[a:b]
            out[k] = np.degrees(np.arccos(np.clip((r @ r.T).min(), -1.0, 1.0)))
    return out


def outside_box(xyz: np.ndarray, centres: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Distance outside the box of the camera centres' lo–hi percentiles (never min/max: a few frames of the
    global mapper land far away)."""
    b0, b1 = np.percentile(centres, [lo, hi], axis=0)
    return np.linalg.norm(np.maximum(np.maximum(b0 - xyz, xyz - b1), 0), axis=1)


@node("point_metrics")
def point_metrics(job: Job) -> dict:
    """Per point: reprojection error (px), view count, largest triangulation angle (°) and distance outside the
    camera area, from the COLMAP model's tracks, in the order of the Points (filtered ones included)."""
    import pycolmap

    h = job.input("points")
    if not h.get("model"):
        raise JobError("these Points have no COLMAP model (tracks): connect a mapper's Points")
    root = Path(h.get("bake_dir") or "")
    rec = pycolmap.Reconstruction(str(root / h["model"]))
    with np.load(root / h["file"]) as z:
        ids = z["ids"]
    keep = points_keep(h)
    if keep is not None:
        ids = ids[keep]
    job.progress.set(total=len(ids) or 1, message="reading tracks")
    centres = {i: np.asarray(rec.image(i).projection_center()) for i in rec.reg_image_ids()}
    n = len(ids)
    xyz, err, views = np.empty((n, 3)), np.empty(n), np.empty(n, np.int64)
    track_images = []
    for k, pid in enumerate(ids):
        p = rec.points3D[int(pid)]
        xyz[k], err[k] = p.xyz, p.error
        t = [e.image_id for e in p.track.elements]
        views[k] = len(t)
        track_images.extend(t)
        if k % 20000 == 19999:
            job.progress.advance(20000)
    job.progress.set(fraction=1.0, message="triangulation angles")
    rays = np.array([centres[i] for i in track_images], np.float64).reshape(-1, 3) - np.repeat(xyz, views, axis=0)
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    angle = triangulation_angles(rays, views)
    outside = outside_box(xyz, np.array(list(centres.values())))
    np.savez(job.out_dir / "metrics.npz", error=err, views=views, angle=angle, outside=outside)
    group = lambda key: [dict(id="all", n=n, file="metrics.npz", key=key)]  # noqa: E731
    outputs = {key: dict(type="array", domain=h["hash"], dtype="int" if key == "views" else "float",
                         groups=group(key)) for key in ("error", "views", "angle", "outside")}
    med = lambda a: f"{np.median(a):.3g}" if n else "–"  # noqa: E731
    info = {"points": f"{n:,}", "median": f"error {med(err)} px · {med(views)} views · angle {med(angle)}° · "
                                          f"outside {med(outside)}"}
    return dict(outputs=outputs, info=info)
