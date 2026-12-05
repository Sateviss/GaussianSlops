"""Point measures and filters (BLENDER_PLAN.md §7, Measures and filters): Point Attributes / Distance to Cameras →
Compare → Filter Points."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import bpy
import numpy as np

from .. import engine
from ..core import arrays
from ..core.coords import matrix, scale_of
from ..core.sfm import capture_groups, outside_box
from ..engine import NodeError
from .base import SplattingNode, on_change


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
    through Filter Cameras."""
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
    array_inputs = {"selection": "points"}
    input_tips = {"points": "The points to filter",
                  "selection": "Which points to keep (true/false per point), measured on these Points, e.g. "
                               "Compare: Point Attributes' Reprojection Error ≤ 2. Combine criteria with Boolean "
                               "Math. A Boolean keeps all (true) or none (false). Unlinked: all"}
    outputs_def = (("points", "Points", "points"),)
    output_tips = {"points": "The kept points (their tracks and colours unchanged). Arrays measured on the input "
                             "Points don't fit these: measure again or filter first"}
    required_inputs = ("points",)

    def compute(self, inputs, values):
        out, info = apply_selection(inputs["points"], inputs.get("selection"), "points")
        return {"points": out}, info


def apply_selection(h: dict, sel: dict | None, noun: str) -> tuple[dict, dict]:
    """Points or Splats with the elements `sel` marks true kept: the same file plus a kept-element mask over it
    (`keep`, `source` = the unfiltered handle's hash). No Selection: all."""
    if not sel:
        n = element_groups(h)[0][1]
        return h, {"kept": f"{n:,} of {n:,} {noun} (no Selection: all)"}
    if sel.get("domain") not in same_points(h):
        raise NodeError(f"Selection must be an Array on these {noun.capitalize()} (measured on the "
                        f"{noun.capitalize()} linked here)")
    try:
        a = arrays.load(sel)[0]
    except arrays.ArrayError as e:
        raise NodeError(str(e)) from e
    if a.dtype != np.bool_:
        raise NodeError("Selection must be yes/no: turn the measure into one with Compare")
    before = keep_mask(h)
    if before is None:
        keep = a.copy()
    else:
        if int(before.sum()) != len(a):
            raise NodeError(f"Selection has {len(a)} values for {int(before.sum())} {noun}")
        keep = before.copy()
        keep[before] = a
    n0 = int(h.get("n") or len(a))
    tag = hashlib.sha1(f"{h['hash']}|{sel.get('hash')}".encode()).hexdigest()[:16]
    out = {k: v for k, v in h.items() if k not in ("hash", "ready", "domain", "aliases")}
    src = h.get("source", h["hash"])  # the unfiltered handle the mask runs over
    out.update(n=int(keep.sum()), source=src,
               keep=dict(type="array", domain=src, dtype="bool", hash=f"keep_{tag}",
                         groups=[dict(id="all", n=len(keep))], values=[keep]))
    return out, {"kept": f"{int(a.sum()):,} of {n0 if before is None else len(a):,} {noun} "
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
    array_inputs = {"colour": "points"}  # a field linked to Colour is made on these Points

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


class SplattingRandomValueNode(SplattingNode, bpy.types.Node):
    """A random number per element. With nothing linked it is a field: the node it reaches makes it on its own
    data (Filter Points' Selection: one per point; through Math or Compare too), like Geometry Nodes' Random
    Value. With Points or Cameras linked it is an Array on them. On Points each point keeps its value whatever
    was filtered before (the values are drawn over the whole points file), so a subsample stays put while
    thresholds change"""

    bl_idname = "SplattingRandomValueNode"
    bl_label = "Random Value"
    bl_icon = "MOD_NOISE"

    kind = "LIGHT"
    node_type = "random_value"
    node_version = 1
    inputs_def = (("points", "Points", "points", False), ("cameras", "Cameras", "cameras", False))
    input_tips = {"points": "Points to give a random value each (optional: unlinked, the output is a field)",
                  "cameras": "Cameras to give a random value per frame (optional: unlinked, the output is a field)"}
    params_def = (
        ("min", "Min", "float", dict(default=0.0, soft_min=-100.0, soft_max=100.0,
                                     description="Smallest value (Float: included; Integer: included)")),
        ("max", "Max", "float", dict(default=1.0, soft_min=-100.0, soft_max=100.0,
                                     description="Largest value (Float: excluded; Integer: included)")),
        ("mean", "Mean", "float", dict(default=1.0, soft_min=-100.0, soft_max=100.0,
                                       description="Normal: the centre. Exponential, Poisson: the average. "
                                                   "Log-Normal: the median")),
        ("std_dev", "Std Dev", "float", dict(default=0.25, min=0.0, soft_max=100.0,
                                             description="Normal: the spread. Log-Normal: the spread of the "
                                                         "logarithm (0.1 ≈ ±10 %)")),
        ("probability", "Probability", "float", dict(default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                                                     description="Boolean: share of elements that are true")),
        ("seed", "Seed", "int", dict(default=0, min=0, description="Another seed draws other values")),
    )
    outputs_def = (("value", "Value", "array"),)
    output_tips = {"value": "One random value per element: a Selection in Boolean mode (Filter Points), else a "
                            "measure for Compare or Math. Unlinked inputs: a field, made where it's used"}
    hashed_props = ("data_type",)

    def _sync_type(self, context):
        self.sync_sockets()
        on_change(self, context)

    data_type: bpy.props.EnumProperty(
        name="Type", default="BOOL", update=_sync_type,
        items=[("BOOL", "Boolean", "True with the given Probability: a random subsample"),
               ("FLOAT", "Float", "A number from the chosen distribution"),
               ("INT", "Integer", "A whole number from the chosen distribution")])
    float_distribution: bpy.props.EnumProperty(
        name="Distribution", default="UNIFORM", update=_sync_type,
        items=[("UNIFORM", "Uniform", "Every value between Min and Max equally likely"),
               ("NORMAL", "Normal", "Bell curve around Mean, Std Dev wide"),
               ("EXPONENTIAL", "Exponential", "Positive values, small ones most likely, averaging Mean"),
               ("LOG_NORMAL", "Log-Normal", "Positive values around a Median, spread by a factor (sizes, "
                                            "durations)")])
    int_distribution: bpy.props.EnumProperty(
        name="Distribution", default="UNIFORM", update=_sync_type,
        items=[("UNIFORM", "Uniform", "Every whole number from Min to Max equally likely"),
               ("POISSON", "Poisson", "Counts averaging Mean (0, 1, 2, …)")])

    def distribution(self) -> str:
        return {"FLOAT": self.float_distribution, "INT": self.int_distribution}.get(self.data_type, "UNIFORM")

    def used_params(self) -> set:
        if self.data_type == "BOOL":
            return {"probability", "seed"}
        return {"seed"} | {"UNIFORM": {"min", "max"}, "NORMAL": {"mean", "std_dev"}, "EXPONENTIAL": {"mean"},
                           "LOG_NORMAL": {"mean", "std_dev"}, "POISSON": {"mean"}}[self.distribution()]

    def sync_sockets(self):
        super().sync_sockets()
        used = self.used_params()
        for s in self.inputs:
            if s.identifier in ("min", "max", "mean", "std_dev", "probability"):
                s.enabled = s.identifier in used
            if s.identifier == "mean":
                s.name = "Median" if self.distribution() == "LOG_NORMAL" else "Mean"

    def hashed_settings(self, values):
        out = super().hashed_settings(values)
        out = {k: v for k, v in out.items() if k in self.used_params() or k not in
               ("min", "max", "mean", "std_dev", "probability")}
        if self.distribution() != "UNIFORM":  # uniform draws hash as before distributions existed
            out["distribution"] = self.distribution()
        return out

    def draw_settings(self, context, layout):
        layout.prop(self, "data_type", text="")
        if self.data_type != "BOOL":
            layout.prop(self, "float_distribution" if self.data_type == "FLOAT" else "int_distribution", text="")

    def compute(self, inputs, values):
        pts, cams = inputs.get("points"), inputs.get("cameras")
        linked = [s for s in self.inputs if s.identifier in ("points", "cameras") and s.is_linked]
        if len(linked) > 1:
            raise NodeError("link Points or Cameras (one of them), or neither for a field")
        mode = self.data_type
        dtype = {"BOOL": "bool", "INT": "int", "FLOAT": "float"}[mode]
        args = (mode, int(values.get("seed", 0)), float(values.get("min", 0.0)), float(values.get("max", 1.0)),
                float(values.get("probability", 0.5)), self.distribution(), float(values.get("mean", 1.0)),
                float(values.get("std_dev", 0.25)))  # disabled sockets pass no value
        if not linked:
            what = {"BOOL": f"true for {args[4]:.0%}", "FLOAT": self.distribution().replace("_", "-").lower(),
                    "INT": self.distribution().lower() + " integers"}[mode]
            return {"value": dict(type="field", fn=partial(random_on, args, dtype))}, {"field": what}
        if not (pts or cams):
            raise NodeError(f"{linked[0].name}: the linked node has an error")
        out = random_on(args, dtype, pts or cams)
        what = "points" if pts else "frames"
        got = np.concatenate(arrays.load(out)) if arrays.load(out) else np.zeros(0)
        if mode == "BOOL":
            info = f"{int(got.sum()):,} of {len(got):,} {what} true ({got.mean() if len(got) else 0:.1%})"
        else:
            info = f"{len(got):,} {what}, {got.min() if len(got) else 0:.4g} … {got.max() if len(got) else 0:.4g}"
        return {"value": out}, {"values": info}


def random_on(args: tuple, dtype: str, data: dict) -> dict:
    """Random values (arrays.random_values `args`) as an Array on `data`: Points (drawn over the whole points
    file, so each point keeps its value through filters), else one per frame, grouped like Index."""
    if data.get("type") in ("points", "splats"):
        return point_array(data, "random", dtype, arrays.random_values(file_count(data), *args))
    groups = element_groups(data)
    v = arrays.random_values(sum(c for _g, c in groups), *args).astype(arrays.DTYPES[dtype])
    cuts = np.cumsum([0] + [c for _g, c in groups])
    return arrays.make(data["hash"], [dict(id=g) for g, _c in groups], [v[s:e] for s, e in zip(cuts[:-1], cuts[1:])])


def capture_counts(h: dict) -> list[tuple[str, int]]:
    """(capture id, frames) in the order Arrays on this handle are grouped: Cameras and Views (their kept frames,
    sorted by name), Frames and Video Frames (their captures as listed)."""
    t = h.get("type")
    if t in ("cameras", "views"):
        names = camera_arrays(h, ("names",))["names"]
        return [(c, e - s) for c, s, e in capture_groups(names)]
    if t in ("frames", "video_frames"):
        return [(c["id"], len(c["names"]) if "names" in c else int(c.get("n", 0))) for c in h.get("captures", [])]
    raise NodeError(f"link Cameras, Views, Frames or Video Frames (got {t or 'nothing'})")


def element_groups(h: dict) -> list[tuple[str, int]]:
    """(group id, elements) in the order Arrays on this handle are grouped: Points, Splats and Volumes ("all",
    kept elements), else capture_counts."""
    if h.get("type") in ("points", "splats", "volume"):
        keep = keep_mask(h)
        if keep is not None:
            return [("all", int(keep.sum()))]
        return [("all", file_count(h))]
    return capture_counts(h)


def file_count(h: dict) -> int:
    """Elements in a Points or Splats file (all of them, before any Filter)."""
    try:
        if h.get("type") == "splats":
            from ..core import splats as splat_files

            return splat_files.count(splat_file(h))
        with np.load(points_file(h)) as z:
            return len(z["xyz"])
    except (OSError, KeyError, ValueError) as e:
        raise NodeError(f"can't read the {h.get('type')}: {e}") from e


def splat_file(h: dict) -> Path:
    return Path(h.get("bake_dir") or "") / (h.get("ply") or h["file"])


def fill_field(data: dict, field: dict) -> dict:
    """A field made into an Array on `data` (arrays.is_field)."""
    tag = hashlib.sha1(f"{field.get('hash')}|{data.get('hash')}".encode()).hexdigest()[:16]
    if not data.get("ready", True):
        return dict(type="array", domain=data.get("hash"), ready=False, hash=f"field_{tag}", groups=[])
    try:
        out = dict(field["fn"](data))
    except arrays.ArrayError as e:
        raise NodeError(str(e)) from e
    out.update(hash=f"field_{tag}", ready=True)
    return out


def fill_array(data: dict, single: dict) -> dict:
    """A single value as an Array on `data`: the value for every element (what Index would number)."""
    tag = hashlib.sha1(f"{single.get('hash')}|{single.get('value')}|{data.get('hash')}".encode()).hexdigest()[:16]
    if not data.get("ready", True):
        return dict(type="array", domain=data.get("hash"), ready=False, hash=f"fill_{tag}", groups=[])
    groups = element_groups(data)
    out = arrays.make(data["hash"], [dict(id=c) for c, _n in groups],
                      [np.full(n, single["value"]) for _c, n in groups])
    out.update(hash=f"fill_{tag}", ready=True)
    return out


class _DataNode(SplattingNode):
    """One generic Data input (any link type); the node checks what arrived."""

    old_inputs: tuple[str, ...] = ()  # typed inputs of earlier versions: their links move to Data

    def sync_sockets(self):
        froms = [l.from_socket for s in self.inputs if s.identifier in self.old_inputs for l in s.links]
        for s in [s for s in self.inputs if s.identifier in self.old_inputs]:
            self.inputs.remove(s)
        super().sync_sockets()
        if froms:
            self.id_data.links.new(froms[0], self.inputs["data"])

    def data(self, inputs=None) -> dict:
        sock = self.inputs.get("data")
        if sock is None or not sock.is_linked:
            raise NodeError("link something to Data")
        if inputs is None:
            inputs = engine.result(self).inputs or {}
        h = inputs.get("data")
        if not h:
            raise NodeError("Data: the linked node has no result yet")
        return h


class SplattingIndexNode(_DataNode, bpy.types.Node):
    """The position of each element as Arrays, like Geometry Nodes' Index: 0, 1, 2, … over all points or frames,
    and restarting for each capture. With Math (Modulo) and Compare it picks every N-th frame (Filter Cameras,
    Pick Frames) or the held-out frames (Train Splats)"""

    bl_idname = "SplattingIndexNode"
    bl_label = "Index"
    bl_icon = "LINENUMBERS_ON"

    kind = "LIGHT"
    node_type = "index"
    node_version = 2  # 2: one Data input instead of Points / Cameras / Views
    old_inputs = ("points", "cameras", "views")
    inputs_def = (("data", "Data", "any", False),)
    input_tips = {"data": "What to number: Points, Cameras (their kept frames, sorted by name), Views, Frames or "
                          "Video Frames"}
    outputs_def = (("index", "Index", "array"), ("capture_index", "Index in Capture", "array"))
    output_tips = {"index": "0, 1, 2, … over all elements (frames sorted by name)",
                   "capture_index": "Restarts at 0 for each capture (points: the same as Index). Modulo N = 0 "
                                    "→ every N-th frame of each video"}

    def compute(self, inputs, values):
        h = self.data(inputs)
        if h.get("type") in ("points", "splats"):
            n = element_groups(h)[0][1]
            idx = np.arange(n, dtype=np.int64)
            outs = {k: arrays.make(h["hash"], [dict(id="all")], [idx]) for k in ("index", "capture_index")}
            return outs, {"elements": f"{n:,} {'points' if h['type'] == 'points' else 'splats'}"}
        counts = capture_counts(h)
        defs = [dict(id=c) for c, _n in counts]
        starts = np.cumsum([0] + [n for _c, n in counts])
        index = [np.arange(s, s + n, dtype=np.int64) for s, (_c, n) in zip(starts, counts)]
        in_cap = [np.arange(n, dtype=np.int64) for _c, n in counts]
        outs = {"index": arrays.make(h["hash"], defs, index), "capture_index": arrays.make(h["hash"], defs, in_cap)}
        return outs, {"elements": f"{int(starts[-1]):,} frames in {len(counts)} captures"}


class SplattingCaptureSelectionNode(_DataNode, bpy.types.Node):
    """Yes for the frames of the captures picked in the dropdown (none picked: all), as a Selection: Select
    Cameras keeps those frames, Pick Frames picks only from them, Train Splats' Held Out holds them out. Boolean
    Math combines it with other selections (And: every 3rd frame of these captures)"""

    bl_idname = "SplattingCaptureSelectionNode"
    bl_label = "Capture Selection"
    bl_icon = "FILE_FOLDER"

    kind = "LIGHT"
    node_type = "capture_selection"
    node_version = 2  # 2: one Data input instead of Cameras / Views
    old_inputs = ("cameras", "views")
    inputs_def = (("data", "Data", "any", False),)
    input_tips = {"data": "Whose frames to mark: Cameras, Views, Frames or Video Frames"}
    outputs_def = (("selection", "Selection", "array"),)
    output_tips = {"selection": "True for the frames of the picked captures, per frame of the linked data"}
    hashed_props = ("captures",)

    captures: bpy.props.StringProperty(
        name="Captures", default="", update=on_change,
        description="Capture folders to select (picked in the dropdown; comma-separated); empty = all")

    def choice_items(self, prop):
        return [(c, f"{c} ({n:,} frames)") for c, n in capture_counts(self.data())]

    def compute(self, inputs, values):
        h = self.data(inputs)
        counts = capture_counts(h)
        want = {c.strip() for c in self.captures.split(",") if c.strip()}
        unknown = sorted(want - {c for c, _n in counts})
        if unknown:
            raise NodeError(f"no capture {', '.join(unknown)} in the input")
        vals = [np.full(n, not want or c in want) for c, n in counts]
        n = sum(int(v.sum()) for v in vals)
        out = arrays.make(h["hash"], [dict(id=c) for c, _n in counts], vals)
        return {"selection": out}, {"selected": f"{n:,} of {sum(m for _c, m in counts):,} frames"}

    def draw_settings(self, context, layout):
        from .choices import draw_choices

        draw_choices(layout, self, "captures", "captures")


def add_capture_selection(tree, source, captures: str, location=(0.0, 0.0), selection=None):
    """Capture Selection of `source` (an output socket) for `captures` (comma-separated), ANDed with an existing
    `selection` socket. Returns the resulting Selection socket (rewrites saved Filter Cameras)."""
    x, y = location
    cs = tree.nodes.new("SplattingCaptureSelectionNode")
    cs.location, cs.captures = (x - 440, y), captures
    tree.links.new(source, cs.inputs["data"])
    out = cs.outputs[0]
    if selection is not None:
        b = tree.nodes.new("SplattingBooleanMathNode")
        b.operation, b.location = "AND", (x - 200, y)
        tree.links.new(out, next(s for s in b.inputs if s.identifier == "a"))
        tree.links.new(selection, next(s for s in b.inputs if s.identifier == "b"))
        out = b.outputs[0]
    return out


def add_every_nth(tree, source, every: int, offset: int = 0, invert: bool = False, per_capture: bool = True,
                  location=(0.0, 0.0), selection=None):
    """Index → Math Modulo `every` → Compare = `offset` (→ Boolean Math Not if `invert`; AND with an existing
    `selection` socket first): the generic node chain for "every N-th element". `source` = the output socket
    (Points, Cameras, Views, Frames or Video Frames) to number. Returns the output socket of the resulting Selection. Used to rewrite
    saved trees whose Filter Cameras / Train Splats had every-N-th settings of their own."""
    x, y = location
    idx = tree.nodes.new("SplattingIndexNode")
    idx.location = (x - 640, y)
    tree.links.new(source, idx.inputs["data"])
    mod = tree.nodes.new("SplattingMathNode")
    mod.operation, mod.location = "MODULO", (x - 440, y)
    tree.links.new(idx.outputs["capture_index" if per_capture else "index"],
                   next(s for s in mod.inputs if s.identifier == "a"))
    next(s for s in mod.inputs if s.identifier == "b").default_value = float(every)
    cmp_ = tree.nodes.new("SplattingCompareNode")
    cmp_.operation, cmp_.location = "EQUAL", (x - 240, y)
    tree.links.new(mod.outputs[0], next(s for s in cmp_.inputs if s.identifier == "a"))
    next(s for s in cmp_.inputs if s.identifier == "b").default_value = float(offset)
    out = cmp_.outputs[0]
    for op, other in (("AND", selection), ("NOT", None) if invert else (None, None)):
        if op is None or (op == "AND" and other is None):
            continue
        b = tree.nodes.new("SplattingBooleanMathNode")
        b.operation, b.location = op, (x - 60, y)
        tree.links.new(out, next(s for s in b.inputs if s.identifier == "a"))
        if other is not None:
            tree.links.new(other, next(s for s in b.inputs if s.identifier == "b"))
        out = b.outputs[0]
    return out


CLASSES = [SplattingIndexNode, SplattingCaptureSelectionNode, SplattingPointAttributesNode, SplattingDistanceToCamerasNode, SplattingFilterPointsNode, SplattingSetPointColourNode,
           SplattingRandomValueNode]
