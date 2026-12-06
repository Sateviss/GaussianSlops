"""Depth from AI models and from points, fused back into points (BLENDER_PLAN.md §7 Dense geometry).

Monocular Depth (Depth Anything V2: relative) and Render Points (the Points seen from each frame: measured, with
holes) or PatchMatch (COLMAP stereo: measured, sharp, with holes) → Fill Depth (the holes filled by the relative
maps, fitted per frame) → Prompt Depth (Prompt Depth Anything: sharp full-frame depth at the prompt's scale) → Fuse
Depth (voxel fusion into a Volume; Volume to Points for points). Every node works on undistorted Views. Ref: notebooks/02_depth_prior.py.
"""

from __future__ import annotations

import bpy

from ..core import coords as CO
from ..engine import NodeError
from .base import SplattingNode, on_change

_LOADER = dict(name="Loader Threads", default=4, min=1, max=32,
               description="Threads reading frames and maps ahead. Never changes the result")


def _undistorted(views: dict) -> None:
    if views.get("ready") and (views.get("space") or {}).get("kind") != "undistorted":
        raise NodeError("depth needs pinhole frames: link Undistort's Views")


def _kind(h: dict, want: str, what: str) -> None:
    if h and h.get("ready") and h.get("kind") != want:
        raise NodeError(f"{what} takes {want} depth maps, not {h.get('kind')}")


class _DepthNode(SplattingNode):
    perf_props = (("loader_threads", None),)
    loader_threads: bpy.props.IntProperty(**_LOADER)


class SplattingMonocularDepthNode(_DepthNode, bpy.types.Node):
    """Depth Anything V2 on every frame: relative depth (no scale; larger = closer) at the network's resolution.
    Only a hole filler for Fill Depth: fused on its own it smears nearby objects together"""

    bl_idname = "SplattingMonocularDepthNode"
    bl_label = "Monocular Depth"
    bl_icon = "IMAGE_ZDEPTH"

    node_type = "monocular_depth"
    node_version = 1
    gpu = True
    inputs_def = (("views", "Views", "views", False),)
    input_tips = {"views": "Undistorted Views (Undistort; Filter Cameras before it for a subset of the frames)"}
    outputs_def = (("depth", "Depth Maps", "depth_maps"),)
    output_tips = {"depth": "Relative inverse depth per frame (float16 .npy, short side 518 px)"}
    required_inputs = ("views",)
    hashed_props = ("model",)

    model: bpy.props.EnumProperty(
        name="Model", default="LARGE", update=on_change,
        items=[("SMALL", "Small", "Depth Anything V2 Small (25 M parameters, fastest)"),
               ("BASE", "Base", "Depth Anything V2 Base (98 M)"),
               ("LARGE", "Large", "Depth Anything V2 Large (335 M, sharpest; 1.3 GB download on first use)")])

    def convert_inputs(self, inputs):
        _undistorted(inputs["views"])
        return inputs

    def draw_settings(self, context, layout):
        layout.prop(self, "model")


class SplattingRenderPointsNode(_DepthNode, bpy.types.Node):
    """The Points seen from every frame of the Views: measured depth with holes, at a small size (Prompt Depth
    Anything's prompt size). SfM points use only the points each frame itself observed (nothing behind a wall
    shows through); other points are z-buffered, each covering Point Size"""

    bl_idname = "SplattingRenderPointsNode"
    bl_label = "Render Points"
    bl_icon = "OUTLINER_DATA_POINTCLOUD"

    node_type = "render_points"
    node_version = 1
    gpu = True
    inputs_def = (("points", "Points", "points", False), ("views", "Views", "views", False))
    input_tips = {"points": "Points of the same model (Filter Points' kept points only)",
                  "views": "The undistorted Views to render into"}
    params_def = (
        ("long_side", "Long Side", "int",
         dict(default=256, min=16, soft_max=1024, step=32,
              description="Size of the maps (long side, px). 256 = the LiDAR-like prompt size Prompt Depth "
                          "Anything was trained with")),
        ("point_size", "Point Size", "float",
         dict(default=0.0, min=0.0, soft_max=0.1, precision=4, step=0.1, subtype="DISTANCE", unit="LENGTH",
              description="Seen Points Only off: each point covers the cells this length spans at its depth "
                          "(the fusion voxel size of dense points), so near surfaces close up and hide what is "
                          "behind them. 0 = one cell per point")),
    )
    outputs_def = (("depth", "Depth Maps", "depth_maps"),)
    output_tips = {"depth": "Measured depth per frame (model units, 0 = no point there)"}
    required_inputs = ("points", "views")
    hashed_props = ("seen_only",)

    seen_only: bpy.props.BoolProperty(
        name="Seen Points Only", default=True, update=on_change,
        description="Each frame gets only the points whose track includes it (SfM points: those the frame itself "
                    "observed, so nothing hidden leaks in). Off: every point, z-buffered (fused points have no "
                    "tracks)")

    def hashed_settings(self, values):
        out = super().hashed_settings(values)
        if self.seen_only:
            out.pop("point_size", None)
        return out

    def convert_inputs(self, inputs):
        _undistorted(inputs["views"])
        if inputs["points"].get("ready") and inputs["views"].get("ready") and \
                not CO.same_model(inputs["points"], inputs["views"]):
            raise NodeError("the Points and the Views come from different models")
        return inputs

    def draw_settings(self, context, layout):
        layout.prop(self, "seen_only")


class SplattingFillDepthNode(_DepthNode, bpy.types.Node):
    """Fill the holes of measured depth (Render Points) with relative depth (Monocular Depth), fitted to each
    frame's measured cells (scale and shift of inverse depth, outliers dropped): the hole-free prompt Prompt
    Depth Anything needs, at the measured maps' size"""

    bl_idname = "SplattingFillDepthNode"
    bl_label = "Fill Depth"
    bl_icon = "MOD_SMOOTH"

    node_type = "fill_depth"
    node_version = 1
    inputs_def = (("measured", "Measured", "depth_maps", False), ("relative", "Relative", "depth_maps", False))
    input_tips = {"measured": "Measured depth with holes (Render Points or PatchMatch)",
                  "relative": "Relative depth of the same frames (Monocular Depth)"}
    params_def = (("long_side", "Long Side", "int",
                   dict(default=256, min=16, soft_max=1024, step=32,
                        description="Prompt size (long side, px): larger measured maps (PatchMatch) are averaged "
                                    "down to it over their measured pixels. 256 = Prompt Depth Anything's "
                                    "training size")),
                  ("min_cells", "Min Measured Cells", "int",
                   dict(default=30, min=3, soft_max=1000,
                        description="Frames with fewer measured cells are left out (too little to fit the "
                                    "relative map to)")))
    outputs_def = (("depth", "Depth Maps", "depth_maps"),)
    output_tips = {"depth": "Hole-free depth per frame (model units), clipped to the measured 1st–99th percentile"}
    required_inputs = ("measured", "relative")
    perf_props = ()

    def convert_inputs(self, inputs):
        _kind(inputs["measured"], "metric", "Measured")
        _kind(inputs["relative"], "relative", "Relative")
        return inputs


class SplattingPatchMatchNode(SplattingNode, bpy.types.Node):
    """COLMAP's PatchMatch stereo on every frame of the Views: measured depth where the photos agree (sharp, no
    AI), holes where they don't (blank walls, reflections). GPU; ≈ 8 s per frame at 800 px for both passes, so
    use a subset (Filter Cameras every 3rd before Undistort)"""

    bl_idname = "SplattingPatchMatchNode"
    bl_label = "PatchMatch"
    bl_icon = "MOD_MULTIRES"

    node_type = "patch_match"
    node_version = 1
    gpu = True
    inputs_def = (("views", "Views", "views", False),)
    input_tips = {"views": "Undistorted Views (Undistort). Frames sharing no points with another frame are left "
                           "out (COLMAP would abort on them)"}
    params_def = (
        ("max_image_size", "Max Image Size", "int",
         dict(default=800, min=100, soft_max=3200, step=100,
              description="COLMAP reads the frames at most this large (long side, px); the maps are this size")),
        ("sources", "Sources", "int",
         dict(default=10, min=1, soft_max=30,
              description="Source frames per frame (COLMAP picks those sharing the most points)")),
    )
    outputs_def = (("depth", "Depth Maps", "depth_maps"),)
    output_tips = {"depth": "Measured depth per frame (model units, 0 = no depth)"}
    required_inputs = ("views",)
    hashed_props = ("geometric",)
    perf_props = (("cache_size", None),)

    geometric: bpy.props.BoolProperty(
        name="Geometric Consistency", default=True, update=on_change,
        description="A second pass that makes each frame's depth agree with its sources' (COLMAP's geometric "
                    "maps: far fewer wrong depths; twice the time). Off: the photometric maps")
    cache_size: bpy.props.IntProperty(name="Cache (GB)", default=8, min=1, max=256,
                                      description="RAM COLMAP keeps frames and maps in. Never changes the result")

    def convert_inputs(self, inputs):
        _undistorted(inputs["views"])
        return inputs

    def draw_settings(self, context, layout):
        layout.prop(self, "geometric")


class SplattingPromptDepthNode(_DepthNode, bpy.types.Node):
    """Prompt Depth Anything on every frame with a prompt (Fill Depth): sharp full-frame depth at the prompt's
    scale, at the network's resolution"""

    bl_idname = "SplattingPromptDepthNode"
    bl_label = "Prompt Depth"
    bl_icon = "IMAGE_ZDEPTH"

    node_type = "prompt_depth"
    node_version = 1
    gpu = True
    inputs_def = (("views", "Views", "views", False), ("prompt", "Prompt", "depth_maps", False))
    input_tips = {"views": "The undistorted Views (their photos)",
                  "prompt": "Hole-free depth of the same frames (Fill Depth)"}
    outputs_def = (("depth", "Depth Maps", "depth_maps"),)
    output_tips = {"depth": "Depth per frame (model units)"}
    required_inputs = ("views", "prompt")
    hashed_props = ("model",)

    model: bpy.props.EnumProperty(
        name="Model", default="LARGE", update=on_change,
        items=[("SMALL", "Small", "Prompt Depth Anything ViT-S (fast)"),
               ("LARGE", "Large", "Prompt Depth Anything ViT-L (sharpest; 1.3 GB download on first use)")])

    def convert_inputs(self, inputs):
        _undistorted(inputs["views"])
        _kind(inputs["prompt"], "metric", "Prompt")
        return inputs

    def draw_settings(self, context, layout):
        layout.prop(self, "model")


class SplattingFuseDepthNode(_DepthNode, bpy.types.Node):
    """Depth maps → a Volume: every frame's depth back-projected through its camera (depth edges dropped), one
    voxel per Voxel Size cube with its colour, view count and the mean position of what fell into it, kept when
    enough frames saw it. Volume to Points turns it into Points. Spills to disk, so thousands of frames fit in
    memory"""

    bl_idname = "SplattingFuseDepthNode"
    bl_label = "Fuse Depth"
    bl_icon = "STICKY_UVS_DISABLE"

    node_type = "fuse_depth"
    node_version = 3  # 3: Volume only (Volume to Points for points); 2: Points and Volume
    inputs_def = (("depth", "Depth Maps", "depth_maps", False), ("views", "Views", "views", False))
    input_tips = {"depth": "Metric depth maps (Prompt Depth, Fill Depth or Render Points)",
                  "views": "The Views the maps were made from (cameras and colours)"}
    params_def = (
        ("voxel", "Voxel Size", "float",
         dict(default=0.01, min=1e-5, soft_max=0.1, precision=4, step=0.1, subtype="DISTANCE", unit="LENGTH",
              description="One point per voxel of this size (in the Views' coordinates: after Scale, metres)")),
        ("min_views", "Min Views", "int",
         dict(default=3, min=1, soft_max=20, description="Keep voxels seen by at least this many frames")),
        ("stride", "Stride", "int",
         dict(default=4, min=1, soft_max=16, description="Sample every N-th map pixel in each direction")),
        ("edge", "Edge Cut-off", "float",
         dict(default=0.05, min=0.001, soft_max=0.3, precision=3,
              description="Drop depth edges: |∇ log depth| per map pixel above this (foreground and background "
                          "blur together there)")),
    )
    outputs_def = (("volume", "Volume", "volume"),)
    output_tips = {"volume": "The fused voxels (grids density, views, color): a Volume object in the Viewer, "
                             "Volume to Points for Points, Sample Volume for masks"}
    required_inputs = ("depth", "views")

    def sync_sockets(self):
        # Saved with a Points output: its links now come from a Volume to Points node on the Volume.
        old = next((s for s in self.outputs if s.identifier == "points"), None)
        if old is not None:
            targets = [lk.to_socket for lk in old.links]
            self.outputs.remove(old)
            self.add_missing_outputs()
            if targets:
                tree = self.id_data
                v2p = tree.nodes.new("SplattingVolumeToPointsNode")
                v2p.parent = self.parent
                v2p.location = (self.location.x + self.width + 60, self.location.y - 40)
                vol = next(s for s in self.outputs if s.identifier == "volume")
                tree.links.new(vol, v2p.inputs[0])
                for ts in targets:
                    tree.links.new(v2p.outputs[0], ts)
        super().sync_sockets()

    def convert_inputs(self, inputs):
        _undistorted(inputs["views"])
        _kind(inputs["depth"], "metric", "Fuse Depth")
        return inputs


class SplattingMultiviewVotesNode(_DepthNode, bpy.types.Node):
    """Every frame's depth map votes on every voxel (or point): full where its surface is, empty where it sees past
    it. Arrays on the Volume (or Points): Full, Empty and Empty Share. Empty Share → Compare → Filter Volume cuts
    out what most frames see through, such as blobs that fusion grew around thin objects"""

    bl_idname = "SplattingMultiviewVotesNode"
    bl_label = "Multi-view Votes"
    bl_icon = "CON_CAMERASOLVER"

    node_type = "multiview_votes"
    node_version = 1
    gpu = True
    inputs_def = (("volume", "Volume", "volume", False), ("points", "Points", "points", False),
                  ("depth", "Depth Maps", "depth_maps", False), ("views", "Views", "views", False))
    input_tips = {"volume": "The Volume to score (Fuse Depth; link this or Points)",
                  "points": "The Points to score (link this or a Volume)",
                  "depth": "Metric depth maps (Prompt Depth, Fill Depth or Render Points)",
                  "views": "The Views the maps were made from (their cameras)"}
    params_def = (
        ("tolerance", "Tolerance", "float",
         dict(default=0.05, min=0.001, soft_max=0.3, precision=3, subtype="FACTOR",
              description="A frame votes full when its depth is within this share of the voxel's distance")),
        ("free", "Free Margin", "float",
         dict(default=0.1, min=0.001, soft_max=0.5, precision=3, subtype="FACTOR",
              description="A frame votes empty when even the nearest depth in the 3×3 pixels around is farther "
                          "than the voxel by this share (the 3×3 spares foreground edges)")),
    )
    outputs_def = (("full", "Full", "array"), ("empty", "Empty", "array"), ("share", "Empty Share", "array"))
    output_tips = {"full": "How many frames put their surface at the voxel or point",
                   "empty": "How many frames see past it (their ray passes through it)",
                   "share": "Empty ÷ (Full + Empty), 0..1 (0 without votes); e.g. ≤ 0.3 keeps what most frames "
                            "see as solid"}
    required_inputs = ("depth", "views")

    def convert_inputs(self, inputs):
        if sum(1 for k in ("volume", "points") if inputs.get(k)) != 1:
            raise NodeError("link a Volume or Points (one of them)")
        _undistorted(inputs["views"])
        _kind(inputs["depth"], "metric", "Multi-view Votes")
        return inputs


CLASSES = [SplattingMonocularDepthNode, SplattingRenderPointsNode, SplattingPatchMatchNode, SplattingFillDepthNode,
           SplattingPromptDepthNode, SplattingFuseDepthNode, SplattingMultiviewVotesNode]
