"""Join of Points (BLENDER_PLAN.md §7 Utility): several Points → one points file + Source."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..runtime import Job, JobError, node
from .sfm import points_keep

# Per-point attributes carried over (npz key → dtype); an input without one gets the fill value there.
ATTRIBUTES = {"error": ("float", np.nan), "views": ("int", 0), "angle": ("float", np.nan)}


def coords_matrix(h: dict) -> np.ndarray:
    return np.asarray((h.get("coords") or {}).get("matrix", np.eye(4)), np.float64)


def merge_points(handles: list[dict]) -> dict:
    """The kept points of every input, in the first input's file coordinates (each input's coordinate frame
    applied, so differently aligned or scaled inputs line up), plus `source` = index of the input. Attributes
    any input has are kept, filled (NaN, 0 views) for the points of inputs without them; tracks are dropped."""
    m0_inv = np.linalg.inv(coords_matrix(handles[0]))
    parts, attrs = [], {}
    for i, h in enumerate(handles):
        with np.load(Path(h["bake_dir"]) / h["file"]) as z:
            d = {k: z[k] for k in ("xyz", "rgb", *ATTRIBUTES) if k in z.files}
        keep = points_keep(h)
        if keep is not None:
            d = {k: v[keep] for k, v in d.items()}
        m = m0_inv @ coords_matrix(h)
        xyz = d["xyz"].astype(np.float64) @ m[:3, :3].T + m[:3, 3]
        n = len(xyz)
        rgb = d.get("rgb", np.full((n, 3), 200, np.uint8))
        parts.append((xyz.astype(np.float32), rgb.astype(np.uint8), np.full(n, i, np.int32), d, n))
        attrs.update({k: ATTRIBUTES[k] for k in ATTRIBUTES if k in d})
    out = dict(xyz=np.concatenate([p[0] for p in parts]), rgb=np.concatenate([p[1] for p in parts]),
               source=np.concatenate([p[2] for p in parts]))
    for k, (kind, fill) in attrs.items():
        dt = np.int32 if kind == "int" else np.float32
        out[k] = np.concatenate([p[3][k].astype(dt) if k in p[3] else np.full(p[4], fill, dt) for p in parts])
    return out


@node("join")  # Join's Points type (Frames and Cameras join in Blender)
def merge(job: Job) -> dict:
    handles = job.input("points")
    if isinstance(handles, dict):
        handles = [handles]
    handles = [h for h in handles if h]
    if not handles:
        raise JobError("link one or more Points")
    roots = {(h.get("coords") or {}).get("root") for h in handles}
    if len(roots) > 1 and not all((h.get("coords") or {}).get("aligned") for h in handles):
        raise JobError("the Points come from different models that aren't aligned: Align each one first")
    job.progress.set(message=f"merging {len(handles)} point clouds", fraction=0.1)
    d = merge_points(handles)
    np.savez(job.out_dir / "points.npz", **d)
    n = len(d["xyz"])
    counts = np.bincount(d["source"], minlength=len(handles))
    info = {"points": f"{n:,}"}
    for i, c in enumerate(counts):
        info[f"input {i + 1}"] = f"{c:,} points (Source {i})"
    attributes = {k: ATTRIBUTES[k][0] for k in ATTRIBUTES if k in d}
    pts = dict(type="points", file="points.npz", n=n, attributes=attributes, coords=handles[0].get("coords"))
    source = dict(type="array", domain_of="points", dtype="int",
                  groups=[dict(id="all", n=n, file="points.npz", key="source")])
    return dict(outputs={"points": pts, "source": source}, info=info)
