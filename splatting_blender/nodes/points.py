"""Point measures and filters (BLENDER_PLAN.md §7, Measures and filters): Point Metrics → Compare → Filter Points."""

from __future__ import annotations

import hashlib

import bpy
import numpy as np

from ..core import arrays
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


def same_points(h: dict) -> list[str]:
    """Hashes Arrays on these exact points may carry: their own, and those of the Points they were repainted from
    (Set Point Colour)."""
    return [h.get("hash"), *h.get("aliases", [])]


class SplattingPointMetricsNode(SplattingNode, bpy.types.Node):
    """Per point of a COLMAP model: reprojection error, view count, triangulation angle and distance outside the
    camera area, as Arrays on these Points. Compare them into a Selection for Filter Points"""

    bl_idname = "SplattingPointMetricsNode"
    bl_label = "Point Metrics"
    bl_icon = "PARTICLE_POINT"

    node_type = "point_metrics"
    node_version = 1
    inputs_def = (("points", "Points", "points", False),)
    input_tips = {"points": "Points with tracks: a mapper's Points (or Filter Points of them)"}
    outputs_def = (("error", "Reprojection Error", "array"), ("views", "View Count", "array"),
                   ("angle", "Triangulation Angle", "array"), ("outside", "Outside Cameras", "array"))
    output_tips = {
        "error": "Mean reprojection error of each point in pixels (healthy < 1; floaters often > 2)",
        "views": "How many frames see each point (track length; ≥ 3 is well constrained)",
        "angle": "Largest angle between two rays that see the point, in degrees (< 2° = depth poorly known)",
        "outside": "Distance outside the box of the camera centres (1st–99th percentile), in model units "
                   "(0 inside the area the cameras walked)",
    }
    required_inputs = ("points",)

    def convert_inputs(self, inputs):
        h = inputs["points"]
        if h.get("ready") and not h.get("model"):
            raise NodeError("these Points have no COLMAP model (tracks): connect a mapper's Points")
        return inputs

    def preview(self, inputs, values):
        return {"points": f"{inputs['points'].get('n', 0):,}"}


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
                               "Compare: Point Metrics' Reprojection Error ≤ 2. Combine criteria with Boolean Math"}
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
    """Show these points in one colour in the Viewer (e.g. the points a filter removes: Boolean Math Not on the
    Selection → Filter Points → Set Point Colour). The points themselves are unchanged"""

    bl_idname = "SplattingSetPointColourNode"
    bl_label = "Set Point Colour"
    bl_icon = "COLOR"

    kind = "LIGHT"
    node_type = "set_point_colour"
    node_version = 1
    inputs_def = (("points", "Points", "points", False),)
    input_tips = {"points": "The points to colour"}
    outputs_def = (("points", "Points", "points"),)
    output_tips = {"points": "The same points, shown in the Colour by the Viewer. Arrays measured on the input "
                             "Points still fit them"}
    required_inputs = ("points",)
    hashed_props = ("colour",)

    colour: bpy.props.FloatVectorProperty(name="Colour", subtype="COLOR", size=3, min=0.0, max=1.0,
                                          default=(0.9, 0.1, 0.1), update=on_change,
                                          description="Colour of every point in the Viewer")

    def compute(self, inputs, values):
        pts = inputs["points"]
        out = {k: v for k, v in pts.items() if k not in ("hash", "ready", "domain")}
        out.update(colour=[round(float(c), 4) for c in self.colour], aliases=same_points(pts))
        return {"points": out}, {}

    def draw_settings(self, context, layout):
        layout.prop(self, "colour", text="")


CLASSES = [SplattingPointMetricsNode, SplattingFilterPointsNode, SplattingSetPointColourNode]
