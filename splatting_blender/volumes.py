"""Volume links: voxels on a regular grid (BLENDER_PLAN.md §5, Volume), as Blender's Volume objects and Geometry
Nodes' grids hold them.

A Volume handle points at an npz with one row per active voxel: `ijk` (integer voxel indices: voxel (i, j, k)
spans [i, i + 1) × `voxel` in the files' coordinates), `views` (how many frames saw it), `rgb` (mean colour, 0–255)
and `xyz` (mean position of what fell into it). The worker writes the npz; Blender's own `openvdb` module turns it
into `volume.vdb` next to it when the Viewer first shows it (grids `density` = 1, `views`, `color` in linear RGB),
so the Volume object, Geometry Nodes' grid nodes and renders read the standard format. The worker venv has no
OpenVDB build, so the .vdb is made here.

Filter Volume keeps a subset as a mask over the same file (`keep`, as Filter Points does); everything here reads
only the kept voxels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .core import arrays, coords

VDB = "volume.vdb"
BLOCK = 64  # dense blocks copied into the sparse grid: 64³ floats = 1 MB each
_cache: dict = {}


def npz_path(h: dict) -> Path:
    return Path(h.get("bake_dir") or "") / h["file"]


def keep_mask(h: dict) -> np.ndarray | None:
    """Filter Volume's kept-voxel mask over the file (None: every voxel)."""
    k = h.get("keep")
    return arrays.load(k)[0].astype(bool) if k else None


def load(h: dict) -> dict:
    """The kept voxels as arrays (ijk, views, rgb, xyz) plus `keys` sorted for lookups and `order` into the rows."""
    path = npz_path(h)
    key = (str(path), (h.get("keep") or {}).get("hash"))
    if key not in _cache:
        with np.load(path) as z:
            if "ijk" not in z.files:
                raise ValueError("these voxels have no grid indices: bake Fuse Depth again")
            d = {k: z[k] for k in ("ijk", "views", "rgb", "xyz") if k in z.files}
        keep = keep_mask(h)
        if keep is not None:
            d = {k: v[keep] for k, v in d.items()}
        k = pack(d["ijk"])
        d["order"] = np.argsort(k, kind="stable")
        d["keys"] = k[d["order"]]
        _cache.clear()  # one volume at a time: they can be large
        _cache[key] = d
    return _cache[key]


def pack(ijk: np.ndarray) -> np.ndarray:
    """One int64 per voxel index (21 bits per axis, as the worker's voxel keys)."""
    k = ijk.astype(np.int64) + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def lookup(h: dict, xyz: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Row of the voxel each point falls into (-1: an empty voxel). `xyz` in the coordinates `frame` (a handle's
    coords matrix) maps to; the volume's own matrix brings them onto its grid."""
    d = load(h)
    if not len(d["keys"]):
        return np.full(len(xyz), -1, np.int64)
    m = np.linalg.inv(coords.matrix(h)) @ frame
    p = xyz.astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    ijk = np.floor(p / float(h["voxel"])).astype(np.int64)
    ok = (np.abs(ijk) < (1 << 20)).all(1)
    k = pack(np.where(ok[:, None], ijk, 0))
    pos = np.searchsorted(d["keys"], k).clip(0, len(d["keys"]) - 1)
    return np.where(ok & (d["keys"][pos] == k), d["order"][pos], -1)


def write(path: Path, d: dict) -> None:
    """Voxels (ijk, views, rgb, xyz) as a voxels file."""
    np.savez(path, **{k: d[k] for k in ("ijk", "views", "rgb", "xyz")})


def centres(h: dict) -> np.ndarray:
    """The kept voxels' centres in the file's coordinates ((ijk + ½) × voxel)."""
    return (load(h)["ijk"].astype(np.float64) + 0.5) * float(h["voxel"])


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _fill(grid, ijk: np.ndarray, values: np.ndarray, tolerance) -> None:
    """Active voxels into a sparse grid, one dense 64³ block at a time (openvdb's Python API copies dense arrays;
    cells equal to the background stay inactive)."""
    if not len(ijk):
        return
    blk = ijk // BLOCK
    order = np.lexsort(blk.T[::-1])
    ijk, values, blk = ijk[order], values[order], blk[order]
    cut = np.flatnonzero(np.any(np.diff(blk, axis=0), 1)) + 1
    shape = (BLOCK, BLOCK, BLOCK, *values.shape[1:])
    for s, e in zip(np.r_[0, cut], np.r_[cut, len(ijk)]):
        o = blk[s] * BLOCK
        dense = np.zeros(shape, np.float32)
        loc = ijk[s:e] - o
        dense[loc[:, 0], loc[:, 1], loc[:, 2]] = values[s:e]
        grid.copyFromArray(dense, ijk=tuple(int(x) for x in o), tolerance=tolerance)


def vdb_file(h: dict) -> Path:
    """`volume.vdb` beside the voxels (written once, with Blender's bundled openvdb): grids density (1 in every
    voxel), views and color (linear RGB). Index (i, j, k) sits at the voxel's centre, (i + ½) × voxel."""
    keep = (h.get("keep") or {}).get("hash")
    out = npz_path(h).with_name(f"volume_{keep}.vdb" if keep else VDB)
    src = npz_path(h)
    if out.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    import openvdb as vdb

    d = load(h)
    v = float(h["voxel"])
    tr = vdb.createLinearTransform([[v, 0, 0, 0], [0, v, 0, 0], [0, 0, v, 0], [v / 2, v / 2, v / 2, 1]])
    ijk = d["ijk"].astype(np.int64)
    grids = []
    for name, values, tol in (("density", np.ones(len(ijk), np.float32), 0.0),
                              ("views", d["views"].astype(np.float32), 0.0),
                              ("color", srgb_to_linear(d["rgb"].astype(np.float32) / 255.0), (0.0, 0.0, 0.0))):
        g = vdb.Vec3SGrid() if values.ndim == 2 else vdb.FloatGrid()
        g.name = name
        g.transform = tr
        _fill(g, ijk, values, tol)
        grids.append(g)
    tmp = out.with_suffix(".vdb.tmp")
    vdb.write(str(tmp), grids)
    tmp.replace(out)
    return out
