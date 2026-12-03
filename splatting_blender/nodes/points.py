"""Point measures and filters (BLENDER_PLAN.md §7, Measures and filters): Point Attributes / Distance to Cameras →
Compare → Filter Points."""

from __future__ import annotations

import hashlib
from pathlib import Path

import bpy
import numpy as np

from ..core import arrays
from ..core.coords import matrix, scale_of
from ..core.sfm import outside_box
from ..engine import NodeError
from .base import SplattingNode


def keep_mask(h: dict) -> np.ndarray | None:
    """Filter Points' kept-point mask over the points file (None: every point)."""
    k = h.get("keep")
    if not k:
        return None
    try:
        return arrays.load(k)[0].astype(bool)
    except arrays.ArrayError as e:
        raise NodeError(f"can't read the kept points: {e}") from e


def camera_arrays(h: dict, keys: tuple[str, ...]) -> dict:
    """Per-frame arrays from a Cameras file (names, C, R, K, image_ids), only the kept frames when the Cameras come
    through Select Cameras."""
    try:
        with np.load(Path(h.get("bake_dir") or "") / h["file"]) as z:
            d = {k: z[k] for k in keys}
    except (OSError, KeyError) as e:
        raise NodeError(f"can't read the cameras: {e}") from e
    keep = keep_mask(h)
    return d if keep is None else {k: v[keep] for k, v in d.items()}


def same_points(h: dict) -> list[str]:
    """Hashes Arrays on these exact points may carry: their own, and those of the Points they were repainted from
    (Set Point Colour)."""
    return [h.get("hash"), *h.get("aliases", [])]


# Per-point attributes a Points file may carry (npz key → output socket); producers list theirs in the handle's
# `attributes` (the mappers: all three; later fusion: views).
ATTRIBUTES = {"error": "float", "views": "int", "angle": "float"}


def points_file(h: dict) -> Path:
    return Path(h.get("bake_dir") or "") / h["file"]


def stored_attributes(h: dict) -> dict:
    """The attributes (key: dtype) stored in these Points' file."""
    if h.get("attributes"):
        return h["attributes"]
    try:
        with np.load(points_file(h)) as z:
            keys = set(z.files)
    except OSError:
        return {}
    return {k: d for k, d in ATTRIBUTES.items() if k in keys}


def point_array(h: dict, key: str, dtype: str, values: np.ndarray | None = None) -> dict:
    """An Array on these Points (the kept points' values for filtered Points), in the Array dtype (stored columns
    are float32 / int32): the stored column `key`, or `values` computed over the points file."""
    keep = keep_mask(h)
    if values is None:
        try:
            with np.load(points_file(h)) as z:
                values = z[key]
        except (OSError, KeyError) as e:
            raise NodeError(f"can't read the points' {key}: {e}") from e
    values = np.asarray(values).astype(arrays.DTYPES[dtype])
    if keep is not None and len(values) == len(keep):
        values = values[keep]
    return arrays.make(h["hash"], [dict(id="all")], [values])


class SplattingPointAttributesNode(SplattingNode, bpy.types.Node):
    """The per-point values stored with these Points, as Arrays on them: reprojection error, view count and
    triangulation angle (a mapper's points carry all three). Instant; filtered Points give their kept points'
    values. Compare them into a Selection for Filter Points"""

    bl_idname = "SplattingPointAttributesNode"
    bl_label = "Point Attributes"
    bl_icon = "PARTICLE_POINT"

    kind = "LIGHT"
    node_type = "point_attributes"
    node_version = 1
    inputs_def = (("points", "Points", "points", False),)
    input_tips = {"points": "Any Points: a mapper's (or Filter Points / Set Point Colour of them)"}
    outputs_def = (("error", "Reprojection Error", "array"), ("views", "View Count", "array"),
                   ("angle", "Triangulation Angle", "array"))
    output_tips = {
        "error": "Mean reprojection error of each point in pixels (healthy < 1; floaters often > 2)",
        "views": "How many frames see each point (track length; ≥ 3 is well constrained)",
        "angle": "Largest angle between two rays that see the point, in degrees (< 2° = depth poorly known)",
    }
    required_inputs = ("points",)

    def compute(self, inputs, values):
        h = inputs["points"]
        have = stored_attributes(h)
        missing = [s.name for s in self.outputs if s.is_linked and s.identifier not in have]
        if missing:
            raise NodeError(f"these Points carry no {', '.join(missing)}"
                            + ("" if have else " (only a mapper's points store these)")
                            + (": bake the mapper again to store it" if have and "angle" not in have else ""))
        outs = {k: point_array(h, k, d) for k, d in have.items() if k in ATTRIBUTES}
        info = {"points": f"{int(h.get('n', 0)):,}"}
        if "error" in outs and h.get("n"):
            e = arrays.load(outs["error"])[0]
            v = arrays.load(outs["views"])[0] if "views" in outs else None
            info["median"] = (f"error {np.median(e):.3g} px" + (f" · {np.median(v):.3g} views" if v is not None else "")
                              + (f" · angle {np.median(arrays.load(outs['angle'])[0]):.3g}°" if "angle" in outs else ""))
        return outs, info


class SplattingDistanceToCamerasNode(SplattingNode, bpy.types.Node):
    """How far each point lies outside the area the cameras walked (the box of their centres' 1st–99th
    percentile, so a few far-off frames don't stretch it), as an Array on the Points. Works on any Points in the
    cameras' coordinates"""

    bl_idname = "SplattingDistanceToCamerasNode"
    bl_label = "Distance to Cameras"
    bl_icon = "OUTLINER_OB_CAMERA"

    kind = "LIGHT"
    node_type = "distance_to_cameras"
    node_version = 1
    inputs_def = (("points", "Points", "points", False), ("cameras", "Cameras", "cameras", False))
    input_tips = {"points": "The points to measure", "cameras": "The cameras whose centres span the area"}
    outputs_def = (("outside", "Outside Cameras", "array"),)
    output_tips = {"outside": "Distance outside the box of the camera centres (1st–99th percentile), in the Points' units "
                              "(metres after Scale; 0 inside the area the cameras walked). Compare ≤ a margin to drop far floaters"}
    required_inputs = ("points", "cameras")

    def compute(self, inputs, values):
        h, cams = inputs["points"], inputs["cameras"]
        root = lambda x: (x.get("coords") or {}).get("root")  # noqa: E731
        if root(h) and root(cams) and root(h) != root(cams):
            raise NodeError("the Points and Cameras come from different models")
        try:
            with np.load(points_file(h)) as z:
                xyz = z["xyz"].astype(np.float64)
            centres = camera_arrays(cams, ("C",))["C"]
        except (OSError, KeyError) as e:
            raise NodeError(f"can't read the points or cameras: {e}") from e
        if not len(centres):
            raise NodeError("no cameras")
        d = outside_box(xyz, centres) * scale_of(matrix(h))  # in the Points' units (metres once scaled)
        out = point_array(h, "outside", "float", d)
        kept = arrays.load(out)[0]
        share = float((kept > 0).mean()) if len(kept) else 0.0
        return {"outside": out}, {"outside": f"{share:.1%} of {len(kept):,} points outside the camera area"}


class SplattingFilterPointsNode(SplattingNode, bpy.types.Node):
    """Keep the points a Selection marks true (e.g. Compare: Reprojection Error ≤ 2). Instant: the result is the
    same points file with a kept-point mask, so changing the threshold updates the Viewer live"""

    bl_idname = "SplattingFilterPointsNode"
    bl_label = "Filter Points"
    bl_icon = "FILTER"

    kind = "LIGHT"
    node_type = "filter_points"
    node_version = 1
    inputs_def = (("points", "Points", "points", False), ("selection", "Selection", "array", False))
    input_tips = {"points": "The points to filter",
                  "selection": "Which points to keep (true/false per point), measured on these Points, e.g. "
                               "Compare: Point Attributes' Reprojection Error ≤ 2. Combine criteria with Boolean Math"}
    outputs_def = (("points", "Points", "points"),)
    output_tips = {"points": "The kept points (their tracks and colours unchanged). Arrays measured on the input "
                             "Points don't fit these: measure again or filter first"}
    required_inputs = ("points", "selection")

    def compute(self, inputs, values):
        pts, sel = inputs["points"], inputs["selection"]
        if sel.get("domain") not in same_points(pts):
            raise NodeError("Selection must be an Array on these Points (measured on the Points linked here)")
        try:
            a = arrays.load(sel)[0]
        except arrays.ArrayError as e:
            raise NodeError(str(e)) from e
        if a.dtype != np.bool_:
            raise NodeError("Selection must be yes/no: turn the measure into one with Compare")
        before = keep_mask(pts)
        if before is None:
            keep = a.copy()
        else:
            if int(before.sum()) != len(a):
                raise NodeError(f"Selection has {len(a)} values for {int(before.sum())} points")
            keep = before.copy()
            keep[before] = a
        n0 = int(pts.get("n") or len(a))
        tag = hashlib.sha1(f"{pts['hash']}|{sel.get('hash')}".encode()).hexdigest()[:16]
        out = {k: v for k, v in pts.items() if k not in ("hash", "ready", "domain", "aliases")}
        src = pts.get("source", pts["hash"])  # the unfiltered Points the mask runs over
        out.update(n=int(keep.sum()), source=src,
                   keep=dict(type="array", domain=src, dtype="bool", hash=f"keep_{tag}",
                             groups=[dict(id="all", n=len(keep))], values=[keep]))
        return {"points": out}, {"kept": f"{int(a.sum()):,} of {n0 if before is None else len(a):,} points "
                                         f"({a.mean() if len(a) else 0:.0%})"}


class SplattingSetPointColourNode(SplattingNode, bpy.types.Node):
    """Colour these points in the Viewer: one colour, or one per point from a vector Array (r, g, b in 0..1, e.g.
    Combine XYZ of Map Range results) or a number Array (grey). The points themselves are unchanged"""

    bl_idname = "SplattingSetPointColourNode"
    bl_label = "Set Point Colour"
    bl_icon = "COLOR"

    kind = "LIGHT"
    node_type = "set_point_colour"
    node_version = 2  # 2: Colour is an input (a colour or an Array)
    inputs_def = (("points", "Points", "points", False),)
    input_tips = {"points": "The points to colour"}
    params_def = (("colour", "Colour", "vector",
                   dict(default=(0.9, 0.1, 0.1), subtype="COLOR", min=0.0, max=1.0, array=True,
                        description="One colour for every point, or an Array measured on these Points: vectors "
                                    "(r, g, b in 0..1) or numbers (grey, 0 = black, 1 = white)")),)
    outputs_def = (("points", "Points", "points"),)
    output_tips = {"points": "The same points, shown in these colours by the Viewer. Arrays measured on the input "
                             "Points still fit them, and Filter Points keeps the colours"}
    required_inputs = ("points",)

    def compute(self, inputs, values):
        pts, col = inputs["points"], values["colour"]
        out = {k: v for k, v in pts.items() if k not in ("hash", "ready", "domain")}
        if arrays.is_array(col):
            if col.get("domain") not in same_points(pts):
                raise NodeError("Colour must be an Array on these Points (measured on the Points linked here)")
            try:
                v = arrays.load(col)[0].astype(np.float64)
            except arrays.ArrayError as e:
                raise NodeError(str(e)) from e
            rgb = np.clip(v if v.ndim == 2 else np.repeat(v[:, None], 3, axis=1), 0.0, 1.0)
            keep = keep_mask(pts)
            if keep is not None:  # one colour per point of the points file, so later filters keep them right
                full = np.full((len(keep), 3), 0.5)
                full[keep] = rgb
                rgb = full
            tag = hashlib.sha1(f"{pts['hash']}|{col.get('hash')}".encode()).hexdigest()[:16]
            out["colour"] = dict(type="array", domain=out.get("source", pts["hash"]), dtype="vector",
                                 hash=f"colour_{tag}", groups=[dict(id="all", n=len(rgb))], values=[rgb])
        else:
            out["colour"] = [round(float(c), 4) for c in col]
        out["aliases"] = same_points(pts)
        return {"points": out}, {}


CLASSES = [SplattingPointAttributesNode, SplattingDistanceToCamerasNode, SplattingFilterPointsNode, SplattingSetPointColourNode]
