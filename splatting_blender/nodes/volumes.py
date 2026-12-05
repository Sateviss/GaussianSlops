"""Volume nodes (BLENDER_PLAN.md §7, Volume): Volume to Points and Sample Volume, named after Geometry Nodes' Grid to
Points and Sample Grid. Both are instant."""

from __future__ import annotations

import bpy
import numpy as np

from .. import volumes
from ..core import coords
from ..engine import NodeError
from .base import SplattingNode
from .points import point_array, points_file


def _same_model(a: dict, b: dict) -> None:
    if coords.root(a) and coords.root(b) and coords.root(a) != coords.root(b):
        raise NodeError("the Points and the Volume come from different models")


class SplattingVolumeToPointsNode(SplattingNode, bpy.types.Node):
    """One point per active voxel, at the mean position of what fell into it, with its colour and view count
    (Point Attributes' View Count). Compare the view count and Filter Points to keep well-seen voxels"""

    bl_idname = "SplattingVolumeToPointsNode"
    bl_label = "Volume to Points"
    bl_icon = "POINTCLOUD_DATA"

    kind = "LIGHT"
    node_type = "volume_to_points"
    node_version = 1
    inputs_def = (("volume", "Volume", "volume", False),)
    input_tips = {"volume": "A Volume (Fuse Depth)"}
    outputs_def = (("points", "Points", "points"),)
    output_tips = {"points": "The voxels as points (same coordinates)"}
    required_inputs = ("volume",)

    def compute(self, inputs, values):
        h = inputs["volume"]
        out = dict(type="points", file=h["file"], bake_dir=h.get("bake_dir"), n=int(h.get("n", 0)),
                   attributes={"views": "int"}, coords=h.get("coords"))
        return {"points": out}, {"points": f"{out['n']:,} voxels"}


class SplattingSampleVolumeNode(SplattingNode, bpy.types.Node):
    """The voxel each point falls into, as Arrays on the Points: whether it is an active voxel, its view count and
    colour (0 in empty space). E.g. Inside → Filter Points keeps the points on the fused surfaces"""

    bl_idname = "SplattingSampleVolumeNode"
    bl_label = "Sample Volume"
    bl_icon = "VOLUME_DATA"

    kind = "LIGHT"
    node_type = "sample_volume"
    node_version = 1
    inputs_def = (("points", "Points", "points", False), ("volume", "Volume", "volume", False))
    input_tips = {"points": "The points to look up (any Points of the same model: Align and Scale are followed)",
                  "volume": "The Volume to sample (Fuse Depth)"}
    outputs_def = (("inside", "Inside", "array"), ("views", "View Count", "array"), ("colour", "Colour", "array"))
    output_tips = {"inside": "True where the point lies in an active voxel",
                   "views": "How many frames saw the point's voxel (0 in empty space)",
                   "colour": "The voxel's colour, r g b in 0..1 (black in empty space)"}
    required_inputs = ("points", "volume")

    def compute(self, inputs, values):
        h, vol = inputs["points"], inputs["volume"]
        _same_model(h, vol)
        try:
            with np.load(points_file(h)) as z:
                xyz = z["xyz"]
            row = volumes.lookup(vol, xyz, coords.matrix(h))
            d = volumes.load(vol)
        except (OSError, KeyError, ValueError) as e:
            raise NodeError(f"can't read the points or the volume: {e}") from e
        inside = row >= 0
        views = np.where(inside, d["views"][row.clip(0)], 0)
        rgb = np.where(inside[:, None], d["rgb"][row.clip(0)] / 255.0, 0.0)
        outs = {"inside": point_array(h, "inside", "bool", inside), "views": point_array(h, "views", "int", views),
                "colour": point_array(h, "colour", "vector", rgb)}
        share = float(inside.mean()) if len(inside) else 0.0
        return outs, {"inside": f"{share:.1%} of {len(inside):,} points in an active voxel"}


CLASSES = [SplattingVolumeToPointsNode, SplattingSampleVolumeNode]
