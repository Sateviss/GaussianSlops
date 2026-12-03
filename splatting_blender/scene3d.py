"""Viewer objects in the 3D viewport (BLENDER_PLAN.md §7 Utility, §8): Cameras → one mesh of frustums, Points →
a native PointCloud object carrying every per-point value as an attribute.

Objects live in the "Splatting Viewer" collection, one per viewer link, named "<viewer>: <source>", and are
rebuilt only when the handle's hash changes. Sizes come from the 1st–99th percentile of the camera spread, never
min/max (the global mapper places a few frames far away). An unaligned COLMAP model has no "up"; the viewer turns
it so COLMAP's −Y (the first frames' up) points to Blender's +Z, as a display convention only.
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

COLLECTION = "Splatting Viewer"
MATERIAL = "Splatting Points"
_npz: dict = {}


def load_npz(h: dict) -> dict:
    path = Path(h.get("bake_dir") or "") / h["file"]
    key = (str(path), h.get("hash"))
    if key not in _npz:
        with np.load(path) as z:
            _npz[key] = {k: z[k] for k in z.files}
        while len(_npz) > 8:
            _npz.pop(next(iter(_npz)))
    return _npz[key]


def spread(xyz: np.ndarray) -> float:
    """Size of the 1st–99th percentile box (diagonal)."""
    if len(xyz) < 2:
        return 1.0
    lo, hi = np.percentile(xyz, [1, 99], axis=0)
    return float(np.linalg.norm(hi - lo)) or 1.0


def _collection():
    col = bpy.data.collections.get(COLLECTION)
    if col is None:
        col = bpy.data.collections.new(COLLECTION)
    scene = bpy.context.scene
    if scene and col.name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def _replace(name: str, data):
    """The object `name` showing `data` (created in the viewer collection, or its old data swapped out)."""
    obj = bpy.data.objects.get(name)
    if obj is not None and type(obj.data) is not type(data):
        bpy.data.objects.remove(obj)
        obj = None
    if obj is None:
        obj = bpy.data.objects.new(name, data)
        _collection().objects.link(obj)
        return obj
    old, obj.data = obj.data, data
    if old is not None and old.users == 0:
        (bpy.data.meshes if isinstance(old, bpy.types.Mesh) else bpy.data.pointclouds).remove(old)
    return obj


def _orient(obj, h: dict) -> None:
    coords = h.get("coords") or {}
    m = np.asarray(coords.get("matrix", np.eye(4)), np.float64)
    if not coords.get("aligned"):
        m = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64) @ m  # Rx(−90°)
    from mathutils import Matrix

    obj.matrix_world = Matrix(m.tolist())


def show_cameras(name: str, h: dict, scale: float = 1.0):
    """One frustum per registered frame: apex at the camera centre, a rectangle in front with the frame's
    aspect and field of view."""
    z = load_npz(h)
    R, C, K = z["R"], z["C"], z["K"]
    depth = 0.03 * spread(C) * scale
    n = len(C)
    # Corners in camera coordinates (x right, y down, z forward) at `depth`.
    fx, fy, cx, cy, w, hh = (K[:, i] for i in range(6))
    us = np.stack([np.zeros(n), w, w, np.zeros(n)], 1)
    vs = np.stack([np.zeros(n), np.zeros(n), hh, hh], 1)
    corners = np.stack([(us - cx[:, None]) / fx[:, None], (vs - cy[:, None]) / fy[:, None], np.ones((n, 4))], 2) * depth
    world = np.einsum("nij,nkj->nki", R, corners) + C[:, None, :]
    verts = np.concatenate([C[:, None, :], world], 1).reshape(-1, 3)
    base = (np.arange(n) * 5)[:, None]
    edges = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]])
    edges = (edges[None] + base[:, :, None]).reshape(-1, 2)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.edges.add(len(edges))
    mesh.edges.foreach_set("vertices", edges.astype(np.int32).ravel())
    mesh.update()
    obj = _replace(name, mesh)
    _orient(obj, h)
    obj["splatting_hash"] = h.get("hash", "")
    return obj


def _points_material():
    mat = bpy.data.materials.get(MATERIAL)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(MATERIAL)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Col"
    attr.location = (-300, 200)
    if bsdf is not None:
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
        if "Emission Color" in bsdf.inputs:
            nt.links.new(attr.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def show_points(name: str, h: dict, size: float = 1.0, cameras: dict | None = None):
    """Native PointCloud: position, radius, colour "Col" and every other per-point value (error, views, …)."""
    z = load_npz(h)
    xyz = z["xyz"].astype(np.float32)
    n = len(xyz)
    ref = load_npz(cameras)["C"] if cameras else xyz
    radius = 0.0015 * spread(ref) * size
    pc = bpy.data.pointclouds.new(name)
    pc.resize(n)
    pc.attributes["position"].data.foreach_set("vector", xyz.ravel())
    rad = pc.attributes.get("radius") or pc.attributes.new("radius", "FLOAT", "POINT")
    rad.data.foreach_set("value", np.full(n, radius, np.float32))
    if "rgb" in z:
        rgba = np.concatenate([z["rgb"].astype(np.float32) / 255.0, np.ones((n, 1), np.float32)], 1)
        col = pc.attributes.new("Col", "BYTE_COLOR", "POINT")
        col.data.foreach_set("color_srgb", rgba.ravel())
    for key, arr in z.items():
        if key in ("xyz", "rgb", "ids") or arr.ndim != 1 or len(arr) != n:
            continue
        kind = "INT" if np.issubdtype(arr.dtype, np.integer) else "FLOAT"
        a = pc.attributes.new(key, kind, "POINT")
        a.data.foreach_set("value", arr.astype(np.int32 if kind == "INT" else np.float32))
    pc.materials.append(_points_material())
    obj = _replace(name, pc)
    _orient(obj, h)
    obj["splatting_hash"] = h.get("hash", "")
    return obj


def show(prefix: str, entries: list[tuple[str, dict]]) -> list[str]:
    """Build/refresh the 3D objects of a viewer's links; remove its objects for links that are gone. Returns the
    object names."""
    cams = next((h for _n, h in entries if h.get("type") == "cameras" and h.get("ready")), None)
    keep = []
    for name, h in entries:
        if not h.get("ready") or h.get("type") not in ("cameras", "points"):
            continue
        obj_name = f"{prefix}: {name}"
        keep.append(obj_name)
        obj = bpy.data.objects.get(obj_name)
        if obj is not None and obj.get("splatting_hash") == h.get("hash"):
            continue
        if h["type"] == "cameras":
            show_cameras(obj_name, h)
        else:
            show_points(obj_name, h, cameras=cams)
    for obj in list(bpy.data.objects):
        if obj.name.startswith(f"{prefix}: ") and obj.name not in keep and "splatting_hash" in obj:
            bpy.data.objects.remove(obj)
    return keep


def remove_all(prefix: str) -> None:
    for obj in list(bpy.data.objects):
        if obj.name.startswith(f"{prefix}: ") and "splatting_hash" in obj:
            bpy.data.objects.remove(obj)

