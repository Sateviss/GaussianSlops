"""Sparse reconstruction: Attach Intrinsics, Features, Match, Global / Incremental Mapper (BLENDER_PLAN.md §7).

All heavy work is the COLMAP binary in a worker (splatting_worker/nodes/sfm.py). Image names in the database are
`<capture id>/<frame name>`; every capture becomes one COLMAP camera.
"""

from __future__ import annotations

from pathlib import Path

import bpy

from .. import prefs as P
from ..core.sfm import CAMERA_MODELS, GLOBAL_MAPPER_ABOVE, focal_text, overlap_seconds
from ..engine import NodeError
from .base import SplattingNode, on_change

_MODEL_TIPS = {
    "SIMPLE_PINHOLE": "One focal length, no distortion",
    "PINHOLE": "Focal lengths in x and y, no distortion",
    "SIMPLE_RADIAL": "One focal length and one radial distortion term (COLMAP's default)",
    "RADIAL": "One focal length and two radial distortion terms",
    "OPENCV": "fx, fy, two radial and two tangential distortion terms: what phone footage settled on",
}


class SplattingDetectExifNode(SplattingNode, bpy.types.Node):
    """Read camera make, model and focal length from the photos' EXIF (Pillow, in the worker). Photo captures are
    split by device + size, one camera each. Put it before anything that rewrites the photos (Transform Frames),
    which keeps the EXIF focal in step with its crop and scale"""

    bl_idname = "SplattingDetectExifNode"
    bl_label = "Detect EXIF"
    bl_icon = "INFO"

    node_type = "detect_exif"
    inputs_def = (("frames", "Frames", "frames", False),)
    input_tips = {"frames": "Frames with the original photos (Media's Photos, or Combine Frames). Video frames pass "
                            "through with the container's make/model"}
    outputs_def = (("frames", "Frames", "frames"),)
    output_tips = {"frames": "The same frames with EXIF per capture; photo captures split by device + size. Attach "
                             "Intrinsics' From EXIF mode reads the focal"}
    required_inputs = ("frames",)

    def preview(self, inputs, values):
        caps = inputs["frames"].get("captures", [])
        n = sum(len(c.get("names", [])) for c in caps if c.get("kind") != "video")
        return {"_todo": f"reads the EXIF of {n} photos"}


class SplattingAttachIntrinsicsNode(SplattingNode, bpy.types.Node):
    """Start intrinsics for every capture in the Frames: camera model and focal length. Use one node per chain
    when captures need different values, then Combine Frames"""

    bl_idname = "SplattingAttachIntrinsicsNode"
    bl_label = "Attach Intrinsics"
    bl_icon = "CAMERA_DATA"

    node_type = "attach_intrinsics"
    kind = "LAZY"
    inputs_def = (("frames", "Frames", "frames", False),)
    input_tips = {"frames": "Raw frames: Pick Frames, Media photos, Combine Frames or Transform Frames"}
    params_def = (
        ("focal_factor", "Focal × Long Side", "float",
         dict(default=0.0, min=0.0, soft_max=2.0, precision=3, step=1,
              description="Start focal length as a share of the frame's long side; 0 = automatic (photos: their "
                          "EXIF focal, video: COLMAP's 1.2). Phone main camera ≈ 0.67, ≈ 0.73 with stabilisation")),
    )
    outputs_def = (("frames", "Frames", "frames"),)
    output_tips = {"frames": "The same frames, each capture carrying its camera model and start focal"}
    required_inputs = ("frames",)
    hashed_props = ("camera_model",)

    focal_source: bpy.props.EnumProperty(
        name="Focal", default="STATIC", update=on_change, description="Where the start focal comes from",
        items=[("STATIC", "Static", "The Focal × Long Side value for every capture"),
               ("EXIF", "From EXIF", "Each capture's EXIF focal (Detect EXIF upstream); captures without one (video) "
                                     "use Focal × Long Side")])
    camera_model: bpy.props.EnumProperty(
        name="Camera Model", default="OPENCV", update=on_change,
        items=[(m, m.replace("_", " ").title(), _MODEL_TIPS[m]) for m in CAMERA_MODELS],
        description="COLMAP camera model of every capture in these Frames")

    def compute(self, inputs, values):
        h = inputs["frames"]
        if (h.get("space") or {}).get("kind", "raw") != "raw":
            raise NodeError("attach intrinsics to raw frames, before Undistort")
        root = Path(h.get("bake_dir") or "")
        f = float(values["focal_factor"])
        from_exif = self.focal_source == "EXIF"
        if from_exif and not any("exif" in c for c in h.get("captures", [])):
            raise NodeError("From EXIF needs Detect EXIF upstream")
        caps, info = [], {}
        for c in h.get("captures", []):
            fe = (c.get("exif") or {}).get("focal_factor") if from_exif else None
            intr = dict(model=self.camera_model, focal_factor=float(fe or f))
            caps.append(dict(c, dir=str(root / c["dir"]), intrinsics=intr))
            src = " (EXIF)" if fe else " (no EXIF focal)" if from_exif else ""
            info[c["id"]] = f"{self.camera_model} · " + focal_text(intr["focal_factor"], c.get("width"),
                                                                    c.get("height")) + src
        if not caps:
            raise NodeError("the connected Frames are empty")
        return {"frames": dict(h, captures=caps)}, info

    def hashed_settings(self, values):
        s = super().hashed_settings(values)
        if self.focal_source != "STATIC":  # only when it applies, so earlier bakes keep their hashes
            s["focal_source"] = self.focal_source
        return s

    def draw_settings(self, context, layout):
        layout.prop(self, "camera_model", text="")
        layout.prop(self, "focal_source", expand=True)


class SplattingFeaturesNode(SplattingNode, bpy.types.Node):
    """SIFT features of every frame into a fresh COLMAP database (COLMAP binary, GPU unless DSP-SIFT). One
    camera per capture"""

    bl_idname = "SplattingFeaturesNode"
    bl_label = "Features"
    bl_icon = "SNAP_VERTEX"

    node_type = "features"
    gpu = True
    inputs_def = (("frames", "Frames", "frames", False),)
    input_tips = {"frames": "All frames in one link (Combine Frames joins captures). Attach Intrinsics before "
                            "this sets each capture's camera model and start focal"}
    params_def = (
        ("max_image_size", "Max Image Size", "int",
         dict(default=3200, min=400, soft_max=6000, subtype="PIXEL",
              description="Frames are scaled down to this long side for SIFT (COLMAP's default 3200)")),
        ("max_features", "Max Features", "int",
         dict(default=8192, min=500, soft_max=32768, description="Most SIFT features kept per frame")),
    )
    outputs_def = (("database", "Database", "database"),)
    output_tips = {"database": "COLMAP database with cameras, frames and features (no matches yet): goes to Match"}
    required_inputs = ("frames",)
    hashed_props = ("dsp_sift",)
    perf_props = (("gpu_index", "gpu_index"), ("threads", "threads"))

    dsp_sift: bpy.props.BoolProperty(
        name="DSP-SIFT", default=True, update=on_change,
        description="Domain-size pooling and affine shape: more and steadier features on compressed video. Runs on "
                    "the CPU (COLMAP has it only there), so it is slower")
    gpu_index: bpy.props.IntProperty(name="GPU Index", default=0, min=0, max=15,
                                     description="0 = the preferences' default. Never changes the result")
    threads: bpy.props.IntProperty(name="Threads", default=0, min=0, max=256,
                                   description="0 = the preferences' default (automatic). Never changes the result")

    def convert_inputs(self, inputs):
        if inputs["frames"].get("ready") and not inputs["frames"].get("captures"):
            raise NodeError("the connected Frames are empty")
        return inputs

    def preview(self, inputs, values):
        caps = inputs["frames"]["captures"]
        n = sum(len(c.get("names", [])) for c in caps)
        info = {"_total": f"{n} frames in {len(caps)} captures → {len(caps)} cameras"}
        for c in caps:
            intr = c.get("intrinsics")
            info[c["id"]] = (f"{len(c.get('names', []))} frames · " +
                             (f"{intr['model']}, " + focal_text(intr["focal_factor"], c.get("width"), c.get("height"))
                              if intr else "no Attach Intrinsics: COLMAP's default camera"))
        return info


def _mode_changed(self, context):
    self.sync_sockets()
    on_change(self, context)


class SplattingMatchNode(SplattingNode, bpy.types.Node):
    """Match features between frames and verify them geometrically, on a copy of the database (COLMAP's
    matchers on the GPU). Sequential + loop detection links frames within a video and finds the same place
    in other captures"""

    bl_idname = "SplattingMatchNode"
    bl_label = "Match"
    bl_icon = "LINKED"

    node_type = "match"
    gpu = True
    inputs_def = (("database", "Database", "database", False),)
    input_tips = {"database": "Features' database"}
    params_def = (
        ("overlap", "Overlap", "int",
         dict(default=20, min=1, soft_max=60,
              description="Sequential: each frame is matched with this many following frames (by name). Should "
                          "span at least 3 s of footage")),
        ("vocab_images", "Similar Frames", "int",
         dict(default=100, min=5, soft_max=500,
              description="Vocab Tree: each frame is matched with this many most similar frames")),
    )
    outputs_def = (("database", "Database", "database"),)
    output_tips = {"database": "The database with verified matches (descriptors dropped): goes to a mapper"}
    required_inputs = ("database",)
    hashed_props = ("mode", "quadratic", "loop_detection", "guided")
    perf_props = (("gpu_index", "gpu_index"), ("threads", "threads"))

    mode: bpy.props.EnumProperty(
        name="Mode", default="SEQUENTIAL", update=_mode_changed, description="Which frame pairs are matched",
        items=[("SEQUENTIAL", "Sequential", "Neighbouring frames in name order (video order), plus loop detection"),
               ("EXHAUSTIVE", "Exhaustive", "Every pair: most robust, quadratic time (up to ~1000 frames)"),
               ("VOCAB_TREE", "Vocab Tree", "Each frame with its most similar frames anywhere (photo collections)")])
    quadratic: bpy.props.BoolProperty(name="Quadratic Overlap", default=True, update=on_change,
                                      description="Sequential: also match frames 2, 4, 8, 16, … apart")
    loop_detection: bpy.props.BoolProperty(
        name="Loop Detection", default=True, update=on_change,
        description="Sequential: also match each frame with similar frames anywhere (vocabulary tree), which "
                    "connects different captures of the same place")
    guided: bpy.props.BoolProperty(name="Guided Matching", default=True, update=on_change,
                                   description="Re-match with the estimated geometry: more inliers (goes with "
                                               "DSP-SIFT)")
    gpu_index: bpy.props.IntProperty(name="GPU Index", default=0, min=0, max=15,
                                     description="0 = the preferences' default. Never changes the result")
    threads: bpy.props.IntProperty(name="Threads", default=0, min=0, max=256,
                                   description="0 = the preferences' default (automatic). Never changes the result")

    def uses_vocab_tree(self) -> bool:
        return self.mode == "VOCAB_TREE" or (self.mode == "SEQUENTIAL" and self.loop_detection)

    def hashed_settings(self, values):
        s = dict(mode=self.mode, guided=self.guided)
        if self.mode == "SEQUENTIAL":
            s.update(overlap=values["overlap"], quadratic=self.quadratic, loop_detection=self.loop_detection)
        if self.mode == "VOCAB_TREE":
            s.update(vocab_images=values["vocab_images"])
        if self.uses_vocab_tree():
            s["vocab_tree"] = P.prefs().vocab_tree
        return s

    def preview(self, inputs, values):
        h = inputs["database"]
        n = int(h.get("n_images") or sum(len(c.get("names", [])) for c in h.get("captures", [])))
        info = {}
        if self.mode == "SEQUENTIAL":
            for c in h.get("captures", []):
                span = overlap_seconds(c.get("times"), values["overlap"])
                if span is not None and span < 3:
                    info[f"_span_{c['id']}"] = (f"⚠ {c['id']}: overlap spans only {span:.1f} s of footage "
                                                f"(aim for ≥ 3 s: raise Overlap)")
            if len(h.get("captures", [])) > 1 and not self.loop_detection:
                info["_loop"] = "⚠ several captures but no loop detection: they connect only where names are adjacent"
        if self.mode == "EXHAUSTIVE" and n > 1000:
            info["_slow"] = f"⚠ {n} frames: {n * (n - 1) // 2:,} pairs, very slow"
        if self.uses_vocab_tree() and not P.prefs().vocab_tree:
            raise NodeError("set the vocabulary tree in the add-on preferences")
        return info

    def draw_settings(self, context, layout):
        layout.prop(self, "mode", text="")
        if self.mode == "SEQUENTIAL":
            layout.prop(self, "quadratic")
            layout.prop(self, "loop_detection")
        layout.prop(self, "guided")

    def sync_sockets(self):
        super().sync_sockets()
        for s in self.inputs:
            if s.identifier == "overlap":
                s.enabled = self.mode == "SEQUENTIAL"
            elif s.identifier == "vocab_images":
                s.enabled = self.mode == "VOCAB_TREE"


class _Mapper(SplattingNode):
    inputs_def = (("database", "Database", "database", False),)
    input_tips = {"database": "Match's database"}
    outputs_def = (("cameras", "Cameras", "cameras"), ("points", "Points", "points"))
    output_tips = {"cameras": "Registered frames: intrinsics per capture and a pose per frame (largest model)",
                   "points": "Sparse 3D points with colour, error and which frames saw them (tracks)"}
    required_inputs = ("database",)
    perf_props = (("threads", "threads"),)

    refine_focal: bpy.props.BoolProperty(name="Refine Focal Length", default=True, update=on_change,
                                         description="Let bundle adjustment change the focal lengths. Off = keep "
                                                     "the start focal (if fx drifts far from a known value)")
    refine_distortion: bpy.props.BoolProperty(name="Refine Distortion", default=True, update=on_change,
                                              description="Let bundle adjustment change the distortion terms")
    threads: bpy.props.IntProperty(name="Threads", default=0, min=0, max=256,
                                   description="0 = the preferences' default (automatic). Never changes the result")

    def convert_inputs(self, inputs):
        h = inputs["database"]
        if h.get("ready") and not h.get("matched"):
            raise NodeError("the database has no matches: put a Match node before the mapper")
        return inputs


class SplattingGlobalMapperNode(_Mapper, bpy.types.Node):
    """Cameras and points from the matches, all frames at once (COLMAP's global mapper, GLOMAP). Fast; the
    choice above 1000 frames"""

    bl_idname = "SplattingGlobalMapperNode"
    bl_label = "Global Mapper"
    bl_icon = "WORLD"

    node_type = "global_mapper"
    gpu = True  # global positioning runs on the GPU
    params_def = (
        ("max_tracks", "Max Tracks", "int",
         dict(default=0, min=0, soft_max=5_000_000, step=50_000,
              description="Keep only the longest tracks for positioning and bundle adjustment; 0 = all. Memory "
                          "grows with tracks (7000 frames × 1.45 M tracks needed 19 GB)")),
    )
    hashed_props = ("refine_focal", "refine_distortion")

    def draw_settings(self, context, layout):
        layout.prop(self, "refine_focal")
        layout.prop(self, "refine_distortion")


class SplattingIncrementalMapperNode(_Mapper, bpy.types.Node):
    """Cameras and points from the matches, one frame at a time (COLMAP's incremental mapper). Robust on small
    sets; slow above 1000 frames"""

    bl_idname = "SplattingIncrementalMapperNode"
    bl_label = "Incremental Mapper"
    bl_icon = "FORWARD"

    node_type = "incremental_mapper"
    params_def = (
        ("init_min_tri_angle", "Initial Pair Angle", "float",
         dict(default=16.0, min=1.0, soft_max=32.0, precision=1,
              description="Smallest triangulation angle (°) of the first two frames")),
    )
    hashed_props = ("refine_focal", "refine_distortion", "relaxed")

    relaxed: bpy.props.BoolProperty(
        name="Accept Harder Frames", default=False, update=on_change,
        description="Register frames with fewer matches (pose inliers 15, ratio 0.15, min matches 10): fewer "
                    "splits, a few more wrong poses")

    def preview(self, inputs, values):
        n = int(inputs["database"].get("n_images") or 0)
        if n > GLOBAL_MAPPER_ABOVE:
            return {"_slow": f"⚠ {n} frames: above {GLOBAL_MAPPER_ABOVE} the incremental mapper crawls (CPU bundle "
                             "adjustment switches solver); use the Global Mapper"}
        return {}

    def draw_settings(self, context, layout):
        layout.prop(self, "refine_focal")
        layout.prop(self, "refine_distortion")
        layout.prop(self, "relaxed")


CLASSES = [SplattingDetectExifNode, SplattingAttachIntrinsicsNode, SplattingFeaturesNode, SplattingMatchNode, SplattingGlobalMapperNode,
           SplattingIncrementalMapperNode]
