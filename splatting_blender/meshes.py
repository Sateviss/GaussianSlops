"""Mesh links: a polygon mesh in a model's coordinates (BLENDER_PLAN.md §5, Mesh), as the Geometry Nodes node
makes it (e.g. Grid to Mesh on a Volume).

A Mesh handle points at an npz: `verts` (float32, V × 3, the files' coordinates), `face_sizes` (int32, corners per
face), `corner_verts` (int32, vertex of every corner, face after face) and optionally `rgb` (uint8, V × 3, sRGB per
vertex, Blender's `Col`). The Viewer shows it as a mesh object; the Geometry Nodes node's Add to Scene makes an
editable copy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FILE = "mesh.npz"


def path_of(h: dict) -> Path:
    return Path(h.get("bake_dir") or "") / h["file"]


def write(path: Path, verts: np.ndarray, face_sizes: np.ndarray, corner_verts: np.ndarray,
          rgb: np.ndarray | None = None) -> None:
    d = dict(verts=np.ascontiguousarray(verts, np.float32), face_sizes=np.asarray(face_sizes, np.int32),
             corner_verts=np.asarray(corner_verts, np.int32))
    if rgb is not None:
        d["rgb"] = np.asarray(rgb, np.uint8)
    np.savez(path, **d)


def load(h: dict) -> dict:
    with np.load(path_of(h)) as z:
        return {k: z[k] for k in z.files}


def read_mesh(mesh) -> dict:
    """A Blender mesh (e.g. an evaluated one) as the arrays of a mesh file. Colour: the `Col` attribute on points,
    or on face corners averaged per vertex."""
    nv, nf, nc = len(mesh.vertices), len(mesh.polygons), len(mesh.loops)
    verts = np.empty(nv * 3, np.float32)
    mesh.attributes["position"].data.foreach_get("vector", verts)
    sizes = np.empty(nf, np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    corners = np.empty(nc, np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    out = dict(verts=verts.reshape(-1, 3), face_sizes=sizes, corner_verts=corners)
    a = mesh.attributes.get("Col")
    if a is not None and a.domain in ("POINT", "CORNER") and a.data_type in ("BYTE_COLOR", "FLOAT_COLOR"):
        n = nv if a.domain == "POINT" else nc
        c = np.empty(n * 4, np.float32)
        a.data.foreach_get("color_srgb", c)
        c = c.reshape(-1, 4)[:, :3]
        if a.domain == "CORNER":
            acc, cnt = np.zeros((nv, 3)), np.zeros(nv)
            np.add.at(acc, corners, c)
            np.add.at(cnt, corners, 1)
            c = acc / np.maximum(cnt, 1)[:, None]
        out["rgb"] = np.clip(np.round(c * 255), 0, 255).astype(np.uint8)
    return out


def to_blender(name: str, h: dict):
    """A new Blender mesh from a mesh file: the faces and, when it has colours, `Col` per vertex."""
    import bpy

    d = load(h)
    verts, sizes, corners = d["verts"], d["face_sizes"], d["corner_verts"]
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", corners)
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int32) if len(sizes) else sizes)
    mesh.update(calc_edges=True)
    if "rgb" in d and len(d["rgb"]) == len(verts):
        col = mesh.attributes.new("Col", "BYTE_COLOR", "POINT")
        rgba = np.c_[d["rgb"] / 255.0, np.ones(len(verts))].astype(np.float32)
        col.data.foreach_set("color_srgb", rgba.ravel())
    return mesh
