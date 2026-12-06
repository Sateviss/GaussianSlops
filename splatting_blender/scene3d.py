"""Viewer objects in the 3D viewport (BLENDER_PLAN.md §7 Utility, §8): Cameras → one mesh of frustums, Points →
a native PointCloud object carrying every per-point value as an attribute; Splats → Blender's own Gaussian splats
(a point cloud of type 3D Gaussian Splat, all SH bands); Volume → a native Volume object reading the
voxels' `volume.vdb` (volumes.py); Mesh → a mesh object coloured by its `Col` (meshes.py). Filtered Points show only the points they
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

from .core import arrays, sfm
from .core import coords

COLLECTION = "Splatting Viewer"
MATERIAL = "Splatting Points"
MARKER_MATERIAL = "Splatting Markers"
MARKER_RED = (0.9, 0.02, 0.02, 1.0)
# Viridis-like ramp: low → high.
_RAMP = np.array([[0.267, 0.005, 0.329], [0.229, 0.322, 0.546], [0.128, 0.567, 0.551], [0.369, 0.789, 0.383],
                  [0.993, 0.906, 0.144]])
_npz: dict = {}


def load_npz(h: dict) -> dict:
    """The handle's file as arrays. Cameras through Filter Cameras: only the kept frames (every per-frame array)."""
    path = Path(h.get("bake_dir") or "") / h["file"]
    key = (str(path), h.get("hash"))
    if key not in _npz:
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        keep = keep_of(h) if h.get("type") in CAMERA_TYPES else None
        if keep is not None:
            d = {k: (v[keep] if v.ndim and len(v) == len(keep) else v) for k, v in d.items()}
        _npz[key] = d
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
        coll = _data_collection(old)
        if coll is not None:
            coll.remove(old)
    return obj


def _orient(obj, h: dict, matrix: np.ndarray | None = None) -> None:
    """The object's placement is the Viewer's (`matrix`, default the handle's display transform): parent, deltas
    and any move, turn or scale made by hand are reset, and it is shown and in the viewer collection."""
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

    obj.matrix_world = Matrix((coords.display(h) if matrix is None else matrix).tolist())


def camera_index(h: dict, label: str | None, index: int) -> int:
    """Which frame of the Cameras to look through: the one whose image name ends the Viewer's shown item label
    (Frames linked too), else the Item number."""
    names = [str(n) for n in load_npz(h)["names"]]
    if label:
        for k, n in enumerate(names):
            if label == n or label.endswith(("/" + n, ": " + n)):
                return k
    return max(0, min(index, len(names) - 1))


CAMERA_TYPES = ("cameras", "views")  # handles with a cameras.npz (Views: frames + their cameras)


def image_path(h: dict, name: str) -> Path:
    """The image file of the frame `name` (`<capture>/<file>`) of Cameras (their image root) or Views (their frames)."""
    if h.get("type") == "views":
        cap, _, file = name.rpartition("/")
        c = next((c for c in h.get("captures", []) if c["id"] == cap), None)
        if c is not None:
            return Path(h.get("bake_dir") or "") / c["dir"] / file
    return Path(h.get("image_root") or "") / name


def look_through(name: str, h: dict, k: int):
    """A Blender camera at frame k of the Cameras with COLMAP's intrinsics (no distortion: Blender cameras have
    none) and the frame's original image as its background image, which Blender draws in camera view behind the
    points. Becomes the scene camera; the render size becomes the frame's, so the camera frame has its shape."""
    z = load_npz(h)
    fx, _fy, cx, cy, w, hh = (float(v) for v in z["K"][k])
    obj = bpy.data.objects.get(name)
    if obj is not None and obj.type != "CAMERA":
        bpy.data.objects.remove(obj)
        obj = None
    if obj is None:
        obj = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        _collection().objects.link(obj)
    cam = obj.data
    long_side = max(w, hh)
    cam.type, cam.lens_unit, cam.sensor_fit, cam.sensor_width = "PERSP", "MILLIMETERS", "AUTO", 36.0
    cam.lens = fx * 36.0 / long_side
    cam.shift_x, cam.shift_y = (w / 2 - cx) / long_side, (cy - hh / 2) / long_side
    # COLMAP camera axes (x right, y down, z forward) → Blender's (x right, y up, looking down −z).
    m = coords.display(h) @ coords.rigid(z["C"][k], z["R"][k] @ np.diag([1.0, -1.0, -1.0]))
    s = coords.scale_of(m)
    m[:3, :3] /= s
    extent = spread(z["C"]) * s
    cam.clip_start, cam.clip_end = 1e-3 * extent, 100 * extent
    _orient(obj, h, m)
    obj["splatting_cameras"], obj["splatting_frame"] = cameras_file(h), int(k)
    path = image_path(h, str(z["names"][k]))
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.load(str(path), check_existing=False)
        img.name = name
    elif bpy.path.abspath(img.filepath) != str(path):
        img.filepath = str(path)
        img.reload()
    if not cam.background_images:
        bg = cam.background_images.new()
        bg.alpha, bg.display_depth, bg.frame_method = 0.8, "BACK", "STRETCH"
    cam.background_images[0].image = img
    cam.show_background_images = True
    scene = bpy.context.scene
    scene.camera = obj
    scene.render.resolution_x, scene.render.resolution_y = int(w), int(hh)
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    obj["splatting_hash"] = h.get("hash", "")
    return obj


def set_camera_view(on: bool) -> None:
    """Every 3D viewport into camera view (on), or out of it (off)."""
    wm = bpy.context.window_manager
    for win in wm.windows if wm else []:
        for a in win.screen.areas:
            if a.type == "VIEW_3D":
                r3d = a.spaces.active.region_3d
                if on:
                    r3d.view_perspective = "CAMERA"
                elif r3d.view_perspective == "CAMERA":
                    r3d.view_perspective = "PERSP"
                a.tag_redraw()


def camera_values(h: dict, entries: list[tuple[str, dict]]) -> list[tuple[str, np.ndarray]]:
    """(name, one value per shown frame) of the linked Arrays measured on these Cameras (groups per capture, in
    frame order, so their concatenation runs over the kept frames like the Cameras file)."""
    n, out = int(h.get("n") or 0), []
    for name, a in entries:
        if not arrays.is_array(a) or not a.get("ready") or a.get("domain") not in (h.get("hash"), *h.get("aliases", [])):
            continue
        try:
            v = np.concatenate(arrays.load(a))
        except (arrays.ArrayError, ValueError):
            continue
        if len(v) == n:
            out.append((name, v))
    return out


def show_cameras(name: str, h: dict, scale: float = 1.0, extra: list | None = None):
    """One frustum per registered frame: apex at the camera centre, a rectangle in front with the frame's
    aspect and field of view. The rectangle is a face (the object draws as wire), so the Spreadsheet lists one row
    per frame on its Face domain: frame number, capture number and the linked Arrays measured on these Cameras."""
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
    quads = (np.array([1, 2, 3, 4])[None] + base).astype(np.int32)
    mesh.loops.add(4 * n)
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(n)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 4 * n, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    names = z.get("names")
    caps = sfm.capture_groups(names) if names is not None else []
    cap_index = np.zeros(n, np.int32)
    for i, (_c, a, b) in enumerate(caps):
        cap_index[a:b] = i
    columns = [("frame", np.arange(n, dtype=np.int32)), ("capture", cap_index), *(extra or [])]
    for key, v in columns:
        v = np.asarray(v)
        if mesh.attributes.get(key) is not None:  # two links of one name: the first wins
            continue
        if v.ndim == 2 and v.shape[1] == 3:
            a = mesh.attributes.new(key, "FLOAT_VECTOR", "FACE")
            a.data.foreach_set("vector", v.astype(np.float32).ravel())
        elif v.ndim == 1:
            kind = "INT" if np.issubdtype(v.dtype, np.integer) or v.dtype == bool else "FLOAT"
            a = mesh.attributes.new(key, kind, "FACE")
            a.data.foreach_set("value", v.astype(np.int32 if kind == "INT" else np.float32))
    obj = _replace(name, mesh)
    obj.display_type = "WIRE"
    _orient(obj, h)
    obj["splatting_hash"] = h.get("hash", "")
    obj["splatting_cameras"] = cameras_file(h)
    return obj


def cameras_file(h: dict) -> str:
    """The Cameras' file plus their kept-frame mask: the same for every Align / Scale of one model and selection,
    so frame numbers match."""
    path = str(Path(h.get("bake_dir") or "") / h["file"])
    return path + (f"|{h['keep'].get('hash')}" if h.get("keep") else "")


def picked_frames(h: dict, source: str) -> list[int]:
    """Frame numbers of these Cameras picked in the 3D view. source "FRUSTUMS": frustums with a selected vertex
    in the Viewer's frustum meshes (Edit Mode selection); "SHOWN": the frames Look Through Camera shows."""
    path, out = cameras_file(h), set()
    for obj in bpy.data.objects:
        if obj.get("splatting_cameras") != path:
            continue
        if source == "SHOWN" and obj.type == "CAMERA" and "splatting_frame" in obj:
            out.add(int(obj["splatting_frame"]))
        elif source == "FRUSTUMS" and obj.type == "MESH":
            if obj.mode == "EDIT":
                obj.update_from_editmode()
            sel = np.zeros(len(obj.data.vertices), bool)
            obj.data.vertices.foreach_get("select", sel)
            out.update((np.flatnonzero(sel) // 5).tolist())  # 5 vertices per frustum
    return sorted(out)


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
    if n == 0:  # an empty set (a filter that kept nothing): an empty cloud, no attributes to write
        pc.materials.append(_points_material())
        obj = _replace(name, pc)
        _orient(obj, h)
        return obj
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


DOT_MIN_OPACITY = 0.1  # Show as Dots leaves out the nearly transparent Gaussians


def show_splats(name: str, h: dict, dots: bool = False, cameras: dict | None = None):
    """Blender's own Gaussian splats: a point cloud of type 3D Gaussian Splat with the attributes its SPZ importer
    writes (position, scale σ, rotation w x y z, `radiance:base` = SH degree-0 RGB + opacity, `radiance:sh_<k>` =
    the higher SH coefficients), read from the splats' PLY. `dots`: a plain point cloud instead (one small dot per
    Gaussian with opacity ≥ DOT_MIN_OPACITY, coloured by its view-independent colour, sized like Points), far
    lighter to draw and to select in."""
    from .core import splats as splat_files

    path = Path(h.get("bake_dir") or "") / (h.get("ply") or h["file"])
    keep = keep_of(h)  # Filter Splats
    if dots:
        z = splat_files.read_dots(path)
        sel = z["opacity"] >= DOT_MIN_OPACITY
        if keep is not None:
            sel &= keep
        xyz, rgb = z["position"][sel], z["rgb"][sel]
        n = len(xyz)
        pc = bpy.data.pointclouds.new(name)
        pc.resize(n)
        pc.attributes["position"].data.foreach_set("vector", np.ascontiguousarray(xyz, np.float32).ravel())
        ref = load_npz(cameras)["C"] if cameras else xyz
        rad = pc.attributes.get("radius") or pc.attributes.new("radius", "FLOAT", "POINT")
        rad.data.foreach_set("value", np.full(n, 0.0015 * spread(ref), np.float32))
        col = pc.attributes.new("Col", "BYTE_COLOR", "POINT")
        col.data.foreach_set("color_srgb", np.c_[rgb, np.ones(n)].astype(np.float32).ravel())
        op = pc.attributes.new("opacity", "FLOAT", "POINT")
        op.data.foreach_set("value", z["opacity"][sel].astype(np.float32))
        pc.materials.append(_points_material())
        obj = _replace(name, pc)
        _orient(obj, h)
        return obj
    z = splat_files.read(path)
    if keep is not None:
        z = {k: v[keep] for k, v in z.items()}
    n = len(z["position"])
    pc = bpy.data.pointclouds.new(name)
    pc.resize(n)
    pc.type = "GAUSSIAN_SPLAT"

    def put(key, kind, values, prop):
        a = pc.attributes.get(key) or pc.attributes.new(key, kind, "POINT")
        a.data.foreach_set(prop, np.ascontiguousarray(values, np.float32).ravel())

    put("position", "FLOAT_VECTOR", z["position"], "vector")
    put("scale", "FLOAT_VECTOR", z["scale"], "vector")
    put("rotation", "QUATERNION", z["rotation"], "value")
    put("radiance:base", "FLOAT4", np.c_[z["sh0"], z["opacity"]], "vector")
    for k in range(z["shN"].shape[1]):
        put(f"radiance:sh_{k}", "FLOAT_VECTOR", z["shN"][:, k], "vector")
    obj = _replace(name, pc)
    _orient(obj, h)
    return obj


VOLUME_MATERIAL = "Splatting Volume"
VOLUME_MATERIAL_VERSION = 2  # 2: density from the object (per voxel size), emission in the voxels' colour
VOXEL_DEPTH = 3.0  # optical depth of one voxel: a one-voxel shell lets ≈ 5 % through
SOLID_FACTOR = 5.0  # Solid mode's display density per unit of optical depth (measured: ≈ 0.19 per density·length)


def _volume_material():
    """Principled Volume in the voxels' own colours, lit or not (EEVEE and Cycles): density = the `density` grid ×
    the object's `splatting_density` (VOXEL_DEPTH / voxel size), emission = the `color` grid × the same density, so
    a voxel shows its colour at about the opacity one voxel has."""
    mat = bpy.data.materials.get(VOLUME_MATERIAL)
    if mat is not None and mat.get("splatting_version") == VOLUME_MATERIAL_VERSION:
        return mat
    if mat is None:
        mat = bpy.data.materials.new(VOLUME_MATERIAL)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Density Attribute"].default_value = ""
    col = nt.nodes.new("ShaderNodeAttribute")
    col.attribute_name = "color"
    den = nt.nodes.new("ShaderNodeAttribute")
    den.attribute_name = "density"
    per = nt.nodes.new("ShaderNodeAttribute")
    per.attribute_type, per.attribute_name = "OBJECT", "splatting_density"
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(den.outputs["Fac"], mul.inputs[0])
    nt.links.new(per.outputs["Fac"], mul.inputs[1])
    nt.links.new(mul.outputs[0], pv.inputs["Density"])
    nt.links.new(mul.outputs[0], pv.inputs["Emission Strength"])
    nt.links.new(col.outputs["Color"], pv.inputs["Color"])
    nt.links.new(col.outputs["Color"], pv.inputs["Emission Color"])
    nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])
    for n, x, y in ((col, -700, 200), (den, -900, -100), (per, -900, -300), (mul, -600, -200), (pv, -300, 0),
                    (out, 0, 0)):
        n.location = (x, y)
    mat["splatting_version"] = VOLUME_MATERIAL_VERSION
    return mat


def show_volume(name: str, h: dict):
    """A Volume object reading the voxels' `volume.vdb` (written once by volumes.vdb_file), dense enough that one
    voxel is nearly opaque in Solid mode and in renders, whatever the voxel size (a fused Volume is a shell one or
    two voxels thick)."""
    from . import volumes

    path = volumes.vdb_file(h)
    vol = bpy.data.volumes.new(name)
    vol.filepath = str(path)
    vol.materials.append(_volume_material())
    voxel = max(float(h.get("voxel", 0.0)) * coords.scale_of(coords.matrix(h)), 1e-9)  # in scene units
    vol.display.density = SOLID_FACTOR * VOXEL_DEPTH / voxel
    obj = _replace(name, vol)
    obj["splatting_density"] = VOXEL_DEPTH / voxel
    _orient(obj, h)
    return obj


def show_mesh(name: str, h: dict):
    """A mesh object from a mesh file, coloured by its `Col` (the points' material)."""
    from . import meshes

    mesh = meshes.to_blender(name, h)
    mesh.materials.append(_points_material())
    obj = _replace(name, mesh)
    _orient(obj, h)
    return obj


def _red_material():
    mat = bpy.data.materials.get(MARKER_MATERIAL)
    if mat is None:
        mat = bpy.data.materials.new(MARKER_MATERIAL)
        mat.diffuse_color = MARKER_RED  # Solid shading's material colour
        mat.use_nodes = True
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = MARKER_RED
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = MARKER_RED
                bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def _corner_brackets(c: np.ndarray, arm: float = 0.4, width: float = 0.1) -> list[np.ndarray]:
    """An L-shaped face at each corner of one marker (corners in order around it), arms along its edges, in units
    of each edge's length."""
    out = []
    for i in range(4):
        p, nxt, prv = c[i], c[(i + 1) % 4], c[(i - 1) % 4]
        a, b = nxt - p, prv - p
        out.append(np.array([p, p + arm * a, p + arm * a + width * b, p + width * (a + b), p + width * a + arm * b,
                             p + arm * b]))
    return out


def show_markers(name: str, h: dict) -> list:
    """Each triangulated marker as red corner brackets (faces carry `marker_id`) and "#id" in red inside them,
    lying in the marker's plane just in front of its printed face and upright with the print, so the ids to
    type into Align / Scale can be read off the 3D view. Built in Blender world coordinates (the display
    transform applied to the files' corners)."""
    from mathutils import Matrix

    z = load_npz(h)
    ids = z["ids"]
    disp = coords.display(h)
    corners = z["corners"].reshape(-1, 3) @ disp[:3, :3].T + disp[:3, 3]
    corners = corners.reshape(-1, 4, 3)
    mat = _red_material()
    polys = [q for c in corners for q in _corner_brackets(c)]
    verts = np.concatenate(polys) if polys else np.zeros((0, 3))
    faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 6)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    a = mesh.attributes.new("marker_id", "INT", "FACE")
    a.data.foreach_set("value", np.repeat(ids.astype(np.int32), 4))
    mesh.materials.append(mat)
    mesh.update()
    obj = _replace(name, mesh)
    _orient(obj, h, np.eye(4))
    obj.color = MARKER_RED
    labels = []
    for i, mid in enumerate(ids):
        c = corners[i]  # TL, TR, BR, BL of the print
        side = float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1))) or 1.0
        x = (c[1] - c[0]) + (c[2] - c[3])
        x /= np.linalg.norm(x) or 1.0
        y = (c[0] - c[3]) + (c[1] - c[2])
        y -= y.dot(x) * x
        y /= np.linalg.norm(y) or 1.0
        normal = np.cross(x, y)  # out of the printed face
        lname = f"{name} #{int(mid)}"
        curve = bpy.data.curves.new(lname, "FONT")
        curve.body = f"#{int(mid)}"
        curve.size = 0.8 * side
        curve.align_x, curve.align_y = "CENTER", "CENTER"
        curve.materials.append(mat)
        lab = _replace(lname, curve)
        _orient(lab, h, coords.rigid(c.mean(0) + 0.2 * side * normal, np.column_stack([x, y, normal])))
        lab.color = MARKER_RED
        labels.append(lab)
    return [obj, *labels]


def show(prefix: str, entries: list[tuple[str, dict]], colour_by_array: bool = False,
         look: tuple[str | None, int] | None = None, frustums: bool = True, splat_dots: bool = False) -> list[str]:
    """Build/refresh the 3D objects of a viewer's links; remove its objects for links that are gone. Returns the
    object names. Every call resets each object's placement and visibility; the data is rebuilt when its inputs
    or the colour setting change. `colour_by_array`: colour points by the first linked Array measured on them.
    `look` = (shown item label, Item number): also a camera looking through that frame of the first Cameras.
    `frustums` off: Cameras get no frustum mesh (only the look-through camera, if any). `splat_dots`: Splats as
    plain dots instead of Gaussian splats."""
    # The first Cameras with frames (an empty set has none to look through or size points by).
    cams = next((h for _n, h in entries if h.get("type") in CAMERA_TYPES and h.get("ready") and h.get("n") != 0),
                None)
    keep = []
    if look is not None and cams is not None:
        keep.append(look_through(f"{prefix}: camera", cams, camera_index(cams, *look)).name)
    for name, h in entries:
        if not h.get("ready") or h.get("type") not in (*CAMERA_TYPES, "points", "markers", "splats", "volume", "mesh"):
            continue
        if h["type"] in CAMERA_TYPES and not frustums:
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
                       + ([f"c{int(colour_by_array)}"] if h["type"] == "points" else [])
                       + ([f"d{int(splat_dots)}"] if h["type"] == "splats" else [])
                       + ([f"v{VOLUME_MATERIAL_VERSION}"] if h["type"] == "volume" else []))
        obj = bpy.data.objects.get(obj_name)
        if obj is not None and obj.get("splatting_hash") == sig:
            _orient(obj, h)  # same data: only put it back where the Viewer shows it
            if h["type"] in CAMERA_TYPES:
                obj["splatting_cameras"] = cameras_file(h)
            continue
        if h["type"] in CAMERA_TYPES:
            obj = show_cameras(obj_name, h, extra=camera_values(h, entries))
        elif h["type"] == "splats":
            obj = show_splats(obj_name, h, dots=splat_dots, cameras=cams)
        elif h["type"] == "volume":
            obj = show_volume(obj_name, h)
        elif h["type"] == "mesh":
            obj = show_mesh(obj_name, h)
        else:
            obj = show_points(obj_name, h, cameras=cams, extra=extra, colour_by=0 if colour_by_array else -1)
        obj["splatting_hash"] = sig
    for obj in list(bpy.data.objects):
        if obj.name.startswith(f"{prefix}: ") and obj.name not in keep and "splatting_hash" in obj:
            bpy.data.objects.remove(obj)
    return keep


def remove_all(prefix: str) -> None:
    """Remove a Viewer's objects (and their data, images included, once nothing else uses them)."""
    for obj in list(bpy.data.objects):
        if obj.name.startswith(f"{prefix}: ") and "splatting_hash" in obj:
            data = obj.data
            if isinstance(data, bpy.types.Camera) and bpy.context.scene and bpy.context.scene.camera == obj:
                set_camera_view(False)
            imgs = [bg.image for bg in data.background_images if bg.image] if isinstance(data, bpy.types.Camera) else []
            bpy.data.objects.remove(obj)
            for d, coll in [(data, None), *((i, bpy.data.images) for i in imgs)]:
                coll = coll or _data_collection(d)
                if d is not None and coll is not None and d.users == 0:
                    coll.remove(d)


def _data_collection(data):
    for t, coll in ((bpy.types.Mesh, bpy.data.meshes), (bpy.types.Curve, bpy.data.curves),
                    (bpy.types.PointCloud, bpy.data.pointclouds), (bpy.types.Camera, bpy.data.cameras),
                    (bpy.types.Volume, bpy.data.volumes)):
        if isinstance(data, t):
            return coll
    return None

