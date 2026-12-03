"""Viewer objects in the 3D viewport (BLENDER_PLAN.md §7 Utility, §8): Cameras → one mesh of frustums, Points →
a native PointCloud object carrying every per-point value as an attribute. Filtered Points show only the points they
keep. Colour: the points' own, or Set Point Colour's (`colour` in the handle), or one of the Arrays linked to the
same Viewer and measured on the Points (blue → yellow over its 1st–99th percentile); those Arrays are attributes too.

Objects live in the "Splatting Viewer" collection, one per viewer link, named "<viewer>: <source>". They are
rebuilt when the handle's hash changes and put back in place (transform, visibility) on every refresh: the Viewer
owns them. Sizes come from the 1st–99th percentile of the camera spread, never min/max (the global mapper places a
few frames far away). An unaligned COLMAP model has no "up"; the viewer turns
it so COLMAP's −Y (the first frames' up) points to Blender's +Z, as a display convention only.
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from .core import arrays
from .core import coords

COLLECTION = "Splatting Viewer"
MATERIAL = "Splatting Points"
# Viridis-like ramp: low → high.
_RAMP = np.array([[0.267, 0.005, 0.329], [0.229, 0.322, 0.546], [0.128, 0.567, 0.551], [0.369, 0.789, 0.383],
                  [0.993, 0.906, 0.144]])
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
        (bpy.data.meshes if isinstance(old, bpy.types.Mesh) else bpy.data.curves if isinstance(old, bpy.types.Curve)
         else bpy.data.pointclouds).remove(old)
    return obj


def _orient(obj, h: dict) -> None:
    """The object's placement is the Viewer's: parent, deltas and any move, turn or scale made by hand are reset,
    and it is shown and in the viewer collection."""
    obj.parent = None
    obj.delta_location, obj.delta_rotation_euler, obj.delta_scale = (0, 0, 0), (0, 0, 0), (1, 1, 1)
    obj.rotation_mode = "XYZ"
    obj.hide_viewport = obj.hide_render = False
    try:
        obj.hide_set(False)
    except RuntimeError:  # not in the view layer
        pass
    col = _collection()
    if obj.name not in col.objects:
        col.objects.link(obj)
    from mathutils import Matrix

    obj.matrix_world = Matrix(coords.display(h).tolist())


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


def ramp(values: np.ndarray) -> np.ndarray:
    """RGB per value: blue (low) → yellow (high) over the 1st–99th percentile; NaN grey."""
    v = np.asarray(values, np.float64)
    ok = np.isfinite(v)
    out = np.full((len(v), 3), 0.5)
    if ok.any():
        lo, hi = np.percentile(v[ok], [1, 99])
        x = np.clip((v[ok] - lo) / ((hi - lo) or 1.0), 0, 1) * (len(_RAMP) - 1)
        i = np.minimum(x.astype(int), len(_RAMP) - 2)
        f = (x - i)[:, None]
        out[ok] = _RAMP[i] * (1 - f) + _RAMP[i + 1] * f
    return out


def point_arrays(h: dict, entries: list[tuple[str, dict]]) -> list[tuple[str, np.ndarray]]:
    """(name, one value per point of the points file) of the linked Arrays measured on these Points or, for
    filtered Points, on the Points they were filtered from. Values of points a filter removed are NaN."""
    keep = keep_of(h)
    out = []
    for name, a in entries:
        if not arrays.is_array(a) or not a.get("ready"):
            continue
        try:
            if a.get("domain") in (h.get("hash"), *h.get("aliases", [])):
                v = arrays.load(a)[0]
                if keep is not None:
                    full = np.full(len(keep), np.nan)
                    full[keep] = v
                    v = full
            elif keep is not None and a.get("domain") == h.get("source"):
                v = arrays.load(a)[0]
            else:
                continue
        except arrays.ArrayError:
            continue
        out.append((name, v.astype(np.float64)))
    return out


def keep_of(h: dict) -> np.ndarray | None:
    k = h.get("keep")
    if not k:
        return None
    try:
        return arrays.load(k)[0].astype(bool)
    except arrays.ArrayError:
        return None


def show_points(name: str, h: dict, size: float = 1.0, cameras: dict | None = None,
                extra: list | None = None, colour_by: int = -1):
    """Native PointCloud: position, radius, colour "Col" and every other per-point value (error, views, the
    linked Arrays `extra`). `colour_by` = index into `extra` (-1: Set Point Colour's colour, else the points' own)."""
    z = load_npz(h)
    xyz_all = z["xyz"].astype(np.float32)
    keep = keep_of(h)
    order = np.flatnonzero(keep) if keep is not None and len(keep) == len(xyz_all) else np.arange(len(xyz_all))
    xyz = xyz_all[order]
    n = len(xyz)
    ref = load_npz(cameras)["C"] if cameras else xyz
    radius = 0.0015 * spread(ref) * size
    pc = bpy.data.pointclouds.new(name)
    pc.resize(n)
    pc.attributes["position"].data.foreach_set("vector", xyz.ravel())
    rad = pc.attributes.get("radius") or pc.attributes.new("radius", "FLOAT", "POINT")
    rad.data.foreach_set("value", np.full(n, radius, np.float32))
    extra = extra or []
    if 0 <= colour_by < len(extra):
        rgb = ramp(extra[colour_by][1][order])
    elif arrays.is_array(h.get("colour")):  # Set Point Colour: one colour per point of the points file
        try:
            rgb = arrays.load(h["colour"])[0][order].astype(np.float32)
        except (arrays.ArrayError, IndexError):
            rgb = np.full((n, 3), 0.5, np.float32)
    elif h.get("colour"):
        rgb = np.tile(np.asarray(h["colour"][:3], np.float32), (n, 1))
    elif "rgb" in z:
        rgb = z["rgb"][order].astype(np.float32) / 255.0
    else:
        rgb = np.full((n, 3), 0.8)
    rgba = np.concatenate([rgb.astype(np.float32), np.ones((n, 1), np.float32)], 1)
    col = pc.attributes.new("Col", "BYTE_COLOR", "POINT")
    col.data.foreach_set("color_srgb", rgba.ravel())
    for key, arr in [*z.items(), *extra]:
        if key in ("xyz", "rgb", "ids", "radius", "Col") or arr.ndim != 1 or len(arr) != len(xyz_all):
            continue
        kind = "INT" if np.issubdtype(arr.dtype, np.integer) else "FLOAT"
        a = pc.attributes.get(key) or pc.attributes.new(key, kind, "POINT")
        a.data.foreach_set("value", arr[order].astype(np.int32 if kind == "INT" else np.float32))
    pc.materials.append(_points_material())
    obj = _replace(name, pc)
    _orient(obj, h)
    return obj


def show_markers(name: str, h: dict) -> list:
    """One quad per triangulated marker (a face with its `marker_id`) and a text label "#id" above each, so the
    ids to type into Align / Scale can be read off the 3D view."""
    z = load_npz(h)
    ids, corners = z["ids"], z["corners"]
    mesh = bpy.data.meshes.new(name)
    verts = corners.reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 4)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    a = mesh.attributes.new("marker_id", "INT", "FACE")
    a.data.foreach_set("value", ids.astype(np.int32))
    mesh.update()
    obj = _replace(name, mesh)
    _orient(obj, h)
    labels = []
    for i, mid in enumerate(ids):
        c = corners[i]
        side = float(np.linalg.norm(c[1] - c[0])) or 1.0
        lname = f"{name} #{int(mid)}"
        curve = bpy.data.curves.new(lname, "FONT")
        curve.body = f"#{int(mid)}"
        curve.size = side
        curve.align_x, curve.align_y = "CENTER", "CENTER"
        lab = _replace(lname, curve)
        _orient(lab, h)
        from mathutils import Matrix

        x = (c[1] - c[0]) / side
        y = (c[0] - c[3]) / (np.linalg.norm(c[0] - c[3]) or 1.0)
        zax = np.cross(x, y)
        local = np.eye(4)
        local[:3, :3] = np.column_stack([x, y, zax])
        local[:3, 3] = c.mean(0) + 0.6 * side * zax  # just in front of the printed face
        lab.matrix_world = Matrix((coords.display(h) @ local).tolist())
        labels.append(lab)
    return [obj, *labels]


def show(prefix: str, entries: list[tuple[str, dict]], colour_by_array: bool = False) -> list[str]:
    """Build/refresh the 3D objects of a viewer's links; remove its objects for links that are gone. Returns the
    object names. Every call resets each object's placement and visibility; the data is rebuilt when its inputs
    or the colour setting change. `colour_by_array`: colour points by the first linked Array measured on them."""
    cams = next((h for _n, h in entries if h.get("type") == "cameras" and h.get("ready")), None)
    keep = []
    for name, h in entries:
        if not h.get("ready") or h.get("type") not in ("cameras", "points", "markers"):
            continue
        obj_name = f"{prefix}: {name}"
        keep.append(obj_name)
        if h["type"] == "markers":
            for o in show_markers(obj_name, h):
                o["splatting_hash"] = h.get("hash", "")
                keep.append(o.name)
            continue
        extra = point_arrays(h, entries) if h["type"] == "points" else []
        sig = "|".join([h.get("hash", ""), *(a.get("hash", "") for _n, a in entries if arrays.is_array(a))]
                       + ([f"c{int(colour_by_array)}"] if h["type"] == "points" else []))
        obj = bpy.data.objects.get(obj_name)
        if obj is not None and obj.get("splatting_hash") == sig:
            _orient(obj, h)  # same data: only put it back where the Viewer shows it
            continue
        if h["type"] == "cameras":
            obj = show_cameras(obj_name, h)
        else:
            obj = show_points(obj_name, h, cameras=cams, extra=extra, colour_by=0 if colour_by_array else -1)
        obj["splatting_hash"] = sig
    for obj in list(bpy.data.objects):
        if obj.name.startswith(f"{prefix}: ") and obj.name not in keep and "splatting_hash" in obj:
            bpy.data.objects.remove(obj)
    return keep


def remove_all(prefix: str) -> None:
    for obj in list(bpy.data.objects):
        if obj.name.startswith(f"{prefix}: ") and "splatting_hash" in obj:
            bpy.data.objects.remove(obj)

