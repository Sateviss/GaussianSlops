"""Volume nodes (BLENDER_PLAN.md §7, Volume), named after Geometry Nodes' grid nodes and Mesh Boolean: Volume to
Points, Sample Volume, Volume Attributes and Filter Volume are instant; Volume Boolean bakes in Blender."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from .. import volumes
from ..core import coords
from ..engine import NodeError
from .base import SplattingNode, on_change
from .points import apply_selection, element_groups, point_array, points_file


def _same_model(a: dict, b: dict, what: str = "the Points and the Volume") -> None:
    if coords.root(a) and coords.root(b) and coords.root(a) != coords.root(b):
        raise NodeError(f"{what} come from different models")


def _read(fn):
    try:
        return fn()
    except (OSError, KeyError, ValueError) as e:
        raise NodeError(f"can't read the voxels: {e}") from e


def voxel_size(h: dict) -> float:
    """Edge length of one voxel in scene units (the handle stores it in file units)."""
    return float(h.get("voxel", 0.0)) * coords.scale_of(coords.matrix(h))


class SplattingVolumeToPointsNode(SplattingNode, bpy.types.Node):
    """One point per active voxel, at the mean position of what fell into it, with its colour and view count
    (Point Attributes' View Count). Compare the view count and Filter Points to keep well-seen voxels. Voxel Size
    gives the grid's spacing, which Points don't carry"""

    bl_idname = "SplattingVolumeToPointsNode"
    bl_label = "Volume to Points"
    bl_icon = "POINTCLOUD_DATA"

    kind = "LIGHT"
    node_type = "volume_to_points"
    node_version = 2  # 2: Voxel Size output, follows Filter Volume
    inputs_def = (("volume", "Volume", "volume", False),)
    input_tips = {"volume": "A Volume (Fuse Depth, Filter Volume, Volume Boolean)"}
    outputs_def = (("points", "Points", "points"), ("voxel_size", "Voxel Size", "float", False))
    output_tips = {"points": "The voxels as points (same coordinates)",
                   "voxel_size": "Edge length of one voxel, in scene units (after Scale: metres), e.g. for Render "
                                 "Points' Point Size or another Fuse Depth's Voxel Size"}
    required_inputs = ("volume",)

    def compute(self, inputs, values):
        h = inputs["volume"]
        out = dict(type="points", file=h["file"], bake_dir=h.get("bake_dir"), n=int(h.get("n", 0)),
                   attributes={"views": "int"}, coords=h.get("coords"))
        if h.get("keep"):  # Filter Volume's mask: the same rows, so it works as a kept-point mask
            out.update(keep=h["keep"], source=h.get("source"))
        size = voxel_size(h)
        return ({"points": out, "voxel_size": dict(type="float", value=size)},
                {"points": f"{out['n']:,} voxels", "voxel size": f"{size:.4g}"})


class SplattingVolumeAttributesNode(SplattingNode, bpy.types.Node):
    """Each voxel's view count and colour as Arrays on the Volume, like Point Attributes and Splat Attributes.
    Compare them into a Selection for Filter Volume (e.g. View Count ≥ 5 keeps well-seen voxels)"""

    bl_idname = "SplattingVolumeAttributesNode"
    bl_label = "Volume Attributes"
    bl_icon = "VOLUME_DATA"

    kind = "LIGHT"
    node_type = "volume_attributes"
    node_version = 1
    inputs_def = (("volume", "Volume", "volume", False),)
    input_tips = {"volume": "A Volume (Fuse Depth, or Filter Volume of one: its kept voxels)"}
    outputs_def = (("views", "View Count", "array"), ("colour", "Colour", "array"))
    output_tips = {"views": "How many frames saw the voxel", "colour": "Mean colour, r g b in 0..1"}
    required_inputs = ("volume",)

    def compute(self, inputs, values):
        h = inputs["volume"]
        rgb = _read(lambda: np.load(points_file(h))["rgb"]) / 255.0
        outs = {"views": point_array(h, "views", "int"), "colour": point_array(h, "colour", "vector", rgb)}
        return outs, {"voxels": f"{element_groups(h)[0][1]:,}"}


class SplattingFilterVolumeNode(SplattingNode, bpy.types.Node):
    """Keep the voxels a Selection marks true (e.g. Volume Attributes' View Count ≥ 5). Instant: the result is the
    same voxels file with a kept-voxel mask, like Filter Points"""

    bl_idname = "SplattingFilterVolumeNode"
    bl_label = "Filter Volume"
    bl_icon = "FILTER"

    kind = "LIGHT"
    node_type = "filter_volume"
    node_version = 1
    inputs_def = (("volume", "Volume", "volume", False), ("selection", "Selection", "array", False))
    array_inputs = {"selection": "volume"}
    input_tips = {"volume": "The Volume to filter",
                  "selection": "Which voxels to keep (true/false per voxel), measured on this Volume (Volume "
                               "Attributes → Compare), or a field such as Random Value. Unlinked: all"}
    outputs_def = (("volume", "Volume", "volume"),)
    output_tips = {"volume": "The kept voxels (values unchanged)"}
    required_inputs = ("volume",)

    def compute(self, inputs, values):
        out, info = apply_selection(inputs["volume"], inputs.get("selection"), "voxels")
        return {"volume": out}, info


class SplattingSampleVolumeNode(SplattingNode, bpy.types.Node):
    """The voxel each point falls into, as Arrays on the Points: whether it is an active voxel, its view count and
    colour (0 in empty space). E.g. Inside → Filter Points keeps the points on the fused surfaces"""

    bl_idname = "SplattingSampleVolumeNode"
    bl_label = "Sample Volume"
    bl_icon = "VOLUME_DATA"

    kind = "LIGHT"
    node_type = "sample_volume"
    node_version = 2  # 2: follows Filter Volume
    inputs_def = (("points", "Points", "points", False), ("volume", "Volume", "volume", False))
    input_tips = {"points": "The points to look up (any Points of the same model: Align and Scale are followed)",
                  "volume": "The Volume to sample (Fuse Depth, Filter Volume, Volume Boolean)"}
    outputs_def = (("inside", "Inside", "array"), ("views", "View Count", "array"), ("colour", "Colour", "array"))
    output_tips = {"inside": "True where the point lies in an active voxel",
                   "views": "How many frames saw the point's voxel (0 in empty space)",
                   "colour": "The voxel's colour, r g b in 0..1 (black in empty space)"}
    required_inputs = ("points", "volume")

    def compute(self, inputs, values):
        h, vol = inputs["points"], inputs["volume"]
        _same_model(h, vol)

        def read():
            with np.load(points_file(h)) as z:
                xyz = z["xyz"]
            return volumes.lookup(vol, xyz, coords.matrix(h)), volumes.load(vol)

        row, d = _read(read)
        inside = row >= 0
        views = np.where(inside, d["views"][row.clip(0)], 0)
        rgb = np.where(inside[:, None], d["rgb"][row.clip(0)] / 255.0, 0.0)
        outs = {"inside": point_array(h, "inside", "bool", inside), "views": point_array(h, "views", "int", views),
                "colour": point_array(h, "colour", "vector", rgb)}
        share = float(inside.mean()) if len(inside) else 0.0
        return outs, {"inside": f"{share:.1%} of {len(inside):,} points in an active voxel"}


BOOLEAN_OPS = [
    ("INTERSECT", "Intersect", "Voxels of Volume 1 whose centre lies in an active voxel of Volume 2"),
    ("UNION", "Union", "Active voxels of either (both on the same grid: same Voxel Size and coordinates); where "
                       "both have one, the one seen by more frames"),
    ("DIFFERENCE", "Difference", "Voxels of Volume 1 whose centre lies outside Volume 2"),
]


class SplattingVolumeBooleanNode(SplattingNode, bpy.types.Node):
    """Intersect, Union or Difference of two Volumes, like Mesh Boolean: voxels of Volume 1 kept by whether Volume 2
    has their centre (any grids), or the voxels of both (Union: the same grid). Baked in Blender"""

    bl_idname = "SplattingVolumeBooleanNode"
    bl_label = "Volume Boolean"
    bl_icon = "MOD_BOOLEAN"

    node_type = "volume_boolean"
    node_version = 1
    in_blender = True
    hashed_props = ("operation",)
    inputs_def = (("volume_1", "Volume 1", "volume", False), ("volume_2", "Volume 2", "volume", False))
    input_tips = {"volume_1": "The Volume kept or cut (its grid is the result's)",
                  "volume_2": "The Volume it is intersected with, joined with or cut by (same model)"}
    outputs_def = (("volume", "Volume", "volume"),)
    output_tips = {"volume": "The result on Volume 1's grid (a new voxels file)"}
    required_inputs = ("volume_1", "volume_2")

    operation: bpy.props.EnumProperty(name="Operation", items=BOOLEAN_OPS, default="DIFFERENCE", update=on_change)

    def draw_settings(self, context, layout):
        layout.prop(self, "operation", expand=True)

    def convert_inputs(self, inputs):
        a, b = inputs["volume_1"], inputs["volume_2"]
        _same_model(a, b, "the two Volumes")
        if self.operation == "UNION" and a.get("ready") and b.get("ready") and not _same_grid(a, b):
            raise NodeError("Union needs both Volumes on the same grid (same Voxel Size, same Views coordinates); "
                            "Intersect and Difference work across grids")
        return inputs

    def run_in_blender(self, inputs: dict, values: dict, out_dir: Path) -> dict:
        a, b = inputs["volume_1"], inputs["volume_2"]
        da = _read(lambda: volumes.load(a))
        if self.operation == "UNION":
            db = _read(lambda: volumes.load(b))
            cols = {k: np.concatenate([da[k], db[k]]) for k in ("ijk", "views", "rgb", "xyz")}
            key = volumes.pack(cols["ijk"])
            order = np.lexsort((-cols["views"].astype(np.int64), key))  # per voxel: most views first
            first = np.r_[True, key[order][1:] != key[order][:-1]]
            d = {k: v[order[first]] for k, v in cols.items()}
        else:
            inside = _read(lambda: volumes.lookup(b, volumes.centres(a), coords.matrix(a))) >= 0
            keep = inside if self.operation == "INTERSECT" else ~inside
            d = {k: da[k][keep] for k in ("ijk", "views", "rgb", "xyz")}
        volumes.write(Path(out_dir) / "voxels.npz", d)
        n = len(d["ijk"])
        handle = dict(type="volume", file="voxels.npz", n=n, voxel=a["voxel"], grids=a.get("grids"),
                      coords=a.get("coords"))
        return dict(outputs={"volume": handle},
                    info={"voxels": f"{n:,} ({self.operation.title()} of {len(da['ijk']):,} and {b.get('n', 0):,})"})


def _same_grid(a: dict, b: dict) -> bool:
    return (np.isclose(float(a["voxel"]), float(b["voxel"]), rtol=1e-6)
            and np.allclose(coords.matrix(a), coords.matrix(b), atol=1e-9))


CLASSES = [SplattingVolumeToPointsNode, SplattingVolumeAttributesNode, SplattingFilterVolumeNode,
           SplattingSampleVolumeNode, SplattingVolumeBooleanNode]
