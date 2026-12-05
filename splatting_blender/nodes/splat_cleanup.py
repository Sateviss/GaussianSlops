"""Splat cleanup (BLENDER_PLAN.md §7 Filters), the same flow as for points: measure each Gaussian as an Array
(Splat Attributes, Neighbour Distance), turn the measures into a Selection with the math nodes, keep it with
Filter Splats. Filter Splats is a mask over the same splats file, so thresholds update the Viewer live."""

from __future__ import annotations

import bpy
import numpy as np

from ..core import arrays
from ..core import splats as splat_files
from ..core.coords import matrix, scale_of
from ..engine import NodeError
from .base import SplattingNode
from .points import apply_selection, element_groups, point_array, splat_file


def splat_columns(h: dict, names: list[str]) -> dict[str, np.ndarray]:
    """Columns of the splats' PLY (all Gaussians of the file), read without the SH bands."""
    path = splat_file(h)
    try:
        n, props, offset = splat_files.read_header(path)
        v = np.memmap(path, dtype=np.dtype(props), mode="r", offset=offset, shape=(n,))
        return {k: np.asarray(v[k], np.float32) for k in names}
    except (OSError, ValueError) as e:
        raise NodeError(f"can't read the splats: {e}") from e


class SplattingSplatAttributesNode(SplattingNode, bpy.types.Node):
    """Each Gaussian's opacity, size, flatness and colour as Arrays on the Splats. Instant; filtered Splats give
    their kept Gaussians' values. Compare them into a Selection for Filter Splats (e.g. Opacity ≥ 0.05 drops the
    nearly transparent ones)"""

    bl_idname = "SplattingSplatAttributesNode"
    bl_label = "Splat Attributes"
    bl_icon = "SHADING_RENDERED"

    kind = "LIGHT"
    node_type = "splat_attributes"
    node_version = 1
    inputs_def = (("splats", "Splats", "splats", False),)
    input_tips = {"splats": "Trained splats (or Filter Splats of them)"}
    outputs_def = (("opacity", "Opacity", "array"), ("size", "Size", "array"), ("flatness", "Flatness", "array"),
                   ("colour", "Colour", "array"))
    output_tips = {
        "opacity": "0 = invisible … 1 = opaque. Nearly transparent ones (< 0.05) add little but haze",
        "size": "Largest radius (1 σ) in scene units (metres after Scale). Huge ones are often background blobs",
        "flatness": "Smallest radius ÷ largest: 0 = a flat disc or needle, 1 = a ball",
        "colour": "View-independent colour (r, g, b in 0..1, the SH degree-0 band): Set Point Colour-style "
                  "vectors, or Separate XYZ for one channel",
    }
    required_inputs = ("splats",)

    def compute(self, inputs, values):
        h = inputs["splats"]
        c = splat_columns(h, ["opacity", "scale_0", "scale_1", "scale_2", "f_dc_0", "f_dc_1", "f_dc_2"])
        sigma = np.exp(np.stack([c["scale_0"], c["scale_1"], c["scale_2"]], 1).astype(np.float64))
        sigma *= scale_of(matrix(h))
        big, small = sigma.max(1), sigma.min(1)
        rgb = np.clip(0.5 + splat_files.SH_C0 * np.stack([c["f_dc_0"], c["f_dc_1"], c["f_dc_2"]], 1), 0.0, 1.0)
        outs = {"opacity": point_array(h, "opacity", "float", 1.0 / (1.0 + np.exp(-c["opacity"].astype(np.float64)))),
                "size": point_array(h, "size", "float", big),
                "flatness": point_array(h, "flatness", "float", small / np.maximum(big, 1e-30)),
                "colour": point_array(h, "colour", "vector", rgb)}
        n = element_groups(h)[0][1]
        info = {"splats": f"{n:,}"}
        if n:
            op, sz = arrays.load(outs["opacity"])[0], arrays.load(outs["size"])[0]
            info["median"] = f"opacity {np.median(op):.2f} · size {np.median(sz):.3g}"
            info["faint"] = f"{(op < 0.05).mean():.1%} below opacity 0.05"
        return outs, info


class SplattingNeighbourDistanceNode(SplattingNode, bpy.types.Node):
    """Each point's or Gaussian's mean distance to its K nearest neighbours, as an Array on them: large = isolated
    (floaters). A KD-tree on all CPU cores in a worker (≈ a minute for 5 M Gaussians). Threshold with Array
    Statistic + Math (mean + 2 × std, as notebook 03's cleanup does) and Compare"""

    bl_idname = "SplattingNeighbourDistanceNode"
    bl_label = "Neighbour Distance"
    bl_icon = "STICKY_UVS_DISABLE"

    kind = "BAKED"
    node_type = "neighbour_distance"
    node_version = 1
    inputs_def = (("splats", "Splats", "splats", False), ("points", "Points", "points", False))
    input_tips = {"splats": "Splats to measure (link this or Points)",
                  "points": "Points to measure (link this or Splats)"}
    params_def = (("k", "Neighbours", "int", dict(default=20, min=1, soft_max=64,
                                                  description="How many nearest neighbours to average over")),)
    outputs_def = (("distance", "Distance", "array"),)
    output_tips = {"distance": "Mean distance to the K nearest neighbours (among the kept ones, if filtered), in "
                               "scene units (metres after Scale)"}

    def convert_inputs(self, inputs):
        if sum(1 for k in ("splats", "points") if inputs.get(k)) != 1:
            raise NodeError("link Splats or Points (one of them)")
        return inputs


class SplattingFilterSplatsNode(SplattingNode, bpy.types.Node):
    """Keep the Gaussians a Selection marks true (e.g. Compare: Splat Attributes' Opacity ≥ 0.05). Instant: the
    result is the same splats file with a kept-Gaussian mask, so changing the threshold updates the Viewer live"""

    bl_idname = "SplattingFilterSplatsNode"
    bl_label = "Filter Splats"
    bl_icon = "FILTER"

    kind = "LIGHT"
    node_type = "filter_splats"
    node_version = 1
    inputs_def = (("splats", "Splats", "splats", False), ("selection", "Selection", "array", False))
    array_inputs = {"selection": "splats"}
    input_tips = {"splats": "The splats to filter",
                  "selection": "Which Gaussians to keep (true/false each), measured on these Splats. Combine "
                               "criteria with Boolean Math. A Boolean keeps all (true) or none (false). Unlinked: all"}
    outputs_def = (("splats", "Splats", "splats"),)
    output_tips = {"splats": "The kept Gaussians (Viewer, Environment from Splats). Arrays measured on the input "
                             "Splats don't fit these: measure again or filter first"}
    required_inputs = ("splats",)

    def compute(self, inputs, values):
        out, info = apply_selection(inputs["splats"], inputs.get("selection"), "splats")
        return {"splats": out}, info


CLASSES = [SplattingSplatAttributesNode, SplattingNeighbourDistanceNode, SplattingFilterSplatsNode]
