"""Frame Scores → Pick Frames, and Combine Frames (BLENDER_PLAN.md §7, Input & frames)."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from ..core import arrays
from ..core.frames import pick, resize_geometry, transformed_size
from ..engine import NodeError
from .base import SplattingNode, on_change

_times_cache: dict[str, np.ndarray] = {}


def load_times(h: dict, c: dict) -> np.ndarray:
    """Timestamps (s) of every decoded frame of one capture of a Video Frames handle."""
    path = Path(h["bake_dir"]) / c["times_file"]
    key = str(path)
    if key not in _times_cache:
        try:
            with np.load(path) as z:
                _times_cache[key] = z["times"]
        except (OSError, KeyError) as e:
            raise NodeError(f"can't read {path.name}: {e}") from e
    return _times_cache[key]


FORMATS = [("JPEG", "JPEG", "Lossy and small (≈ 0.5 MB per 1080×1920 frame at quality 95)"),
           ("PNG", "PNG", "Lossless, ≈ 5× the size of JPEG: nodes that write frames after each other add no error "
                          "(COLMAP 4.2.1 can't read WebP)")]


def _format_changed(self, context):
    self.sync_sockets()
    on_change(self, context)


class WritesFrames:
    """Mixin for nodes that write frames: a Format setting, JPEG Quality shown only for JPEG."""

    image_format: bpy.props.EnumProperty(name="Format", items=FORMATS, default="JPEG", update=_format_changed,
                                         description="File format of the written frames")

    def hashed_settings(self, values):
        s = super().hashed_settings(values)
        if self.image_format != "JPEG":  # only when it applies, so JPEG bakes keep their hashes
            s["image_format"] = self.image_format
        return s

    def sync_sockets(self):
        super().sync_sockets()
        for sock in self.inputs:
            if sock.identifier == "jpeg_quality" and sock.enabled != (self.image_format == "JPEG"):
                sock.enabled = self.image_format == "JPEG"

    def draw_format(self, layout):
        layout.prop(self, "image_format", expand=True)


class SplattingFrameScoresNode(SplattingNode, bpy.types.Node):
    """Decode each video once: every frame's time (Video Frames) and sharpness (an Array on them). No pixels
    are kept"""

    bl_idname = "SplattingFrameScoresNode"
    bl_label = "Frame Scores"
    bl_icon = "SEQ_HISTOGRAM"

    node_type = "frame_scores"
    node_version = 2
    inputs_def = (("videos", "Videos", "media", True),)
    outputs_def = (("frames", "Video Frames", "video_frames"), ("sharpness", "Sharpness", "array"))
    input_tips = {"videos": "Videos from one or more Media nodes; each video is decoded once"}
    output_tips = {
        "frames": "Every decoded frame of every video: its capture, index and time. No pixels",
        "sharpness": "Variance of the Laplacian per frame (higher = sharper), one value per Video Frame. "
                     "Use as Pick Frames' Score, directly or after math",
    }
    required_inputs = ("videos",)
    perf_props = (("decoder_threads", "decoder_threads"),)

    decoder_threads: bpy.props.IntProperty(name="Decoder Threads", default=0, min=0, max=64,
                                           description="OpenCV decoder threads; 0 = the preferences' default. "
                                                       "Never changes the result")

    def convert_inputs(self, inputs):
        if not any(c.get("kind") == "video" for m in inputs["videos"] for c in m.get("captures", [])):
            raise NodeError("no videos in the connected Media")
        return inputs


class SplattingPickFramesNode(WritesFrames, SplattingNode, bpy.types.Node):
    """Keep one frame per 1/N s, among the selected ones, and write those frames as JPEG or PNG. The count
    updates live; Bake writes them"""

    bl_idname = "SplattingPickFramesNode"
    bl_label = "Pick Frames"
    bl_icon = "SEQ_STRIP_DUPLICATE"

    node_type = "pick_frames"
    node_version = 4
    inputs_def = (("frames", "Video Frames", "video_frames", False), ("selection", "Selection", "array", False))
    input_tips = {
        "frames": "The decoded frames to pick from (Frame Scores' Video Frames)",
        "selection": "Which Video Frames may be picked (true/false per frame), e.g. Compare: Sharpness ≥ "
                     "blur ratio × its Rolling Median. Not connected = every frame",
    }
    params_def = (
        ("fps", "Frames per Second", "float",
         dict(default=5.0, min=0.1, soft_min=1.0, soft_max=30.0, precision=1,
              description="Frames to keep per second of video. About 5 from 60 fps footage; consecutive "
                          "picks should overlap over at least 3 s")),
        ("start", "Start", "float", dict(default=0.0, min=0.0, unit="TIME_ABSOLUTE",
                                         description="Ignore frames before this time (seconds into each video)")),
        ("end", "End", "float", dict(default=0.0, min=0.0, unit="TIME_ABSOLUTE",
                                     description="Ignore frames after this time; 0 = to the end of the video")),
        ("jpeg_quality", "JPEG Quality", "int",
         dict(default=95, min=50, max=100, description="JPEG quality of the written frames")),
    )
    outputs_def = (("frames", "Frames", "frames"),)
    output_tips = {"frames": "The picked frames (JPEG or PNG), one folder per video, in the video's own (distorted) "
                             "space. Available once baked"}
    required_inputs = ("frames",)
    hashed_props = ("mode",)
    perf_props = (("decoder_threads", "decoder_threads"),)

    mode: bpy.props.EnumProperty(
        name="Mode", default="INTERVAL", update=on_change, description="How the frame for each step is chosen",
        items=[("INTERVAL", "Per Interval", "Any selected frame within each 1/N s interval, the one nearest its "
                                            "middle (static scenes: blurry frames are skipped, not their interval)"),
               ("EVEN", "Even Steps", "Only the frame at each 1/N s step; steps whose frame isn't selected are "
                                      "left out (4D shots need even time steps)")])
    decoder_threads: bpy.props.IntProperty(name="Decoder Threads", default=0, min=0, max=64,
                                           description="OpenCV decoder threads; 0 = the preferences' default. "
                                                       "Never changes the result")

    def picks(self, inputs, values) -> tuple[list, dict]:
        """(captures with the picked frame indices and times, info per capture). Cheap: numpy on one number
        per decoded frame, so it runs on every evaluation (live count) and again for the job's plan."""
        frames, sel = inputs["frames"], inputs.get("selection")
        fps, start, end = values["fps"], values["start"], values["end"]
        if fps <= 0:
            raise NodeError("frames per second must be above 0")
        selected = None
        if sel is not None:
            if sel.get("domain") != frames["hash"]:
                raise NodeError("Selection must be an Array on these Video Frames (from the same Frame Scores)")
            try:
                selected = arrays.by_id(sel)
            except arrays.ArrayError as e:
                raise NodeError(str(e)) from e
        out, info = [], {}
        for c in frames["captures"]:
            t = load_times(frames, c)
            s = None if selected is None else selected[c["id"]].astype(bool)
            kept = pick(t, fps, s, start, end, even=self.mode == "EVEN")
            dur = (min(end, float(t[-1])) if end > 0 else float(t[-1])) - start
            rate = len(kept) / dur if dur > 0 else 0.0
            keep = {k: v for k, v in c.items() if k not in ("times_file", "n")}
            out.append(dict(keep, indices=kept.tolist(), times=t[kept].round(4).tolist()))
            info[c["id"]] = f"{len(kept)} of {len(t)} frames ({rate:.1f}/s)" + (
                f", {int((~s).sum())} not selected" if s is not None else "")
        if not any(c["indices"] for c in out):
            raise NodeError("no frames picked: check the time range and the Selection")
        return out, info

    def preview(self, inputs, values):
        return self.picks(inputs, values)[1]

    def job_plan(self, inputs, values):
        caps, info = self.picks(inputs, values)
        return {"captures": caps, "info": info}

    def draw_settings(self, context, layout):
        layout.prop(self, "mode", expand=True)
        self.draw_format(layout)


class SplattingCombineFramesNode(SplattingNode, bpy.types.Node):
    """Join any number of Frames (picked video frames, photos) into one, so one link feeds Features, pairs,
    Undistort and training. Each capture stays its own capture (its own COLMAP camera)"""

    bl_idname = "SplattingCombineFramesNode"
    bl_label = "Combine Frames"
    bl_icon = "SELECT_EXTEND"

    node_type = "combine_frames"
    kind = "LAZY"
    inputs_def = (("frames", "Frames", "frames", True),)
    outputs_def = (("frames", "Frames", "frames"),)
    input_tips = {"frames": "Any number of Frames: Pick Frames outputs, Media photos, other Combine Frames"}
    output_tips = {"frames": "All captures of the inputs, in link order"}
    required_inputs = ("frames",)

    def compute(self, inputs, values):
        caps, info, spaces = [], {}, []
        for h in inputs["frames"]:
            spaces.append(h.get("space") or {"kind": "raw"})
            root = Path(h.get("bake_dir") or "")
            for c in h.get("captures", []):
                # Each input has its own bake folder: make the image folder absolute.
                caps.append(dict(c, dir=str(root / c["dir"])))
                info[c["id"]] = f"{len(c.get('names', []))} frames"
        if any(s != spaces[0] for s in spaces[1:]):
            raise NodeError("the inputs are in different spaces (raw / undistorted): combine before Undistort")
        ids = [c["id"] for c in caps]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise NodeError(f"{dup[0]} comes in twice")
        if not caps:
            raise NodeError("the connected Frames are empty")
        return {"frames": dict(type="frames", space=spaces[0], captures=caps)}, info


ROTATIONS = [("NONE", "None", "Keep the orientation"), ("CW90", "90° Clockwise", "Turn a quarter clockwise"),
             ("180", "180°", "Turn upside down"), ("CCW90", "90° Counter-clockwise", "Turn a quarter counter-clockwise")]


class SplattingTransformFramesNode(WritesFrames, SplattingNode, bpy.types.Node):
    """Crop, flip, rotate in quarter turns and scale every frame, and write the results as JPEG or PNG. Use it before
    anything measures the frames (intrinsics, features): those depend on the image geometry"""

    bl_idname = "SplattingTransformFramesNode"
    bl_label = "Transform Frames"
    bl_icon = "ORIENTATION_GIMBAL"

    node_type = "transform_frames"
    node_version = 3  # 2: pixels as stored (EXIF orientation ignored); 3: photos keep their EXIF, updated
    inputs_def = (("frames", "Frames", "frames", False),)
    input_tips = {"frames": "The frames to transform: Pick Frames, Media photos or Combine Frames"}
    _crop = dict(default=0.0, min=0.0, max=0.45, subtype="FACTOR", precision=3)
    params_def = (
        ("crop_left", "Crop Left", "float", dict(_crop, description="Share of the width cut off on the left")),
        ("crop_right", "Crop Right", "float", dict(_crop, description="Share of the width cut off on the right")),
        ("crop_top", "Crop Top", "float", dict(_crop, description="Share of the height cut off at the top")),
        ("crop_bottom", "Crop Bottom", "float",
         dict(_crop, description="Share of the height cut off at the bottom")),
        ("scale", "Scale", "float",
         dict(default=1.0, min=0.05, max=1.0, subtype="FACTOR",
              description="Size factor after cropping (1 = keep). Features' max image size already limits what "
                          "COLMAP reads, so scale down only to save disk space or time")),
        ("jpeg_quality", "JPEG Quality", "int",
         dict(default=95, min=50, max=100, description="JPEG quality of the written frames")),
    )
    outputs_def = (("frames", "Frames", "frames"),)
    output_tips = {"frames": "The transformed frames, one folder per capture, same captures and frame names "
                             "(extension of the Format). A start focal (EXIF, intrinsics) follows the new geometry. "
                             "Available once baked"}
    required_inputs = ("frames",)
    hashed_props = ("rotate", "flip_x", "flip_y")

    rotate: bpy.props.EnumProperty(name="Rotate", items=ROTATIONS, default="NONE", update=on_change,
                                   description="Turn every frame by quarter turns (after cropping and flipping)")
    flip_x: bpy.props.BoolProperty(name="Flip X", default=False, update=on_change,
                                   description="Mirror left to right (after cropping)")
    flip_y: bpy.props.BoolProperty(name="Flip Y", default=False, update=on_change,
                                   description="Mirror top to bottom (after cropping)")

    def convert_inputs(self, inputs):
        h = inputs["frames"]
        if (h.get("space") or {}).get("kind", "raw") != "raw":
            raise NodeError("transform raw frames, before Undistort")
        if h.get("ready") and not h.get("captures"):  # not baked yet: no captures to check
            raise NodeError("the connected Frames are empty")
        return inputs

    def preview(self, inputs, values):
        s = self.hashed_settings(values)
        if s["crop_left"] + s["crop_right"] >= 0.9 or s["crop_top"] + s["crop_bottom"] >= 0.9:
            raise NodeError("the crop leaves less than 10 % of the frame")
        info = {}
        for c in inputs["frames"]["captures"]:
            n = len(c.get("names", []))
            if c.get("width") and c.get("height"):
                w, h = transformed_size(c["width"], c["height"], s)
                info[c["id"]] = f"{n} frames, {c['width']}×{c['height']} → {w}×{h}"
            else:
                info[c["id"]] = f"{n} frames"
        return info

    def draw_settings(self, context, layout):
        self.draw_format(layout)
        layout.prop(self, "rotate", text="")
        row = layout.row(align=True)
        row.prop(self, "flip_x", toggle=True)
        row.prop(self, "flip_y", toggle=True)


def _resize_mode_changed(self, context):
    self.sync_sockets()
    on_change(self, context)


class SplattingResizeFramesNode(WritesFrames, SplattingNode, bpy.types.Node):
    """Bring every frame to one size (photos are often much larger than video frames): a long side, or a width ×
    height filled with a centre crop or fitted inside. Aspect ratios are kept: pixels stay square"""

    bl_idname = "SplattingResizeFramesNode"
    bl_label = "Resize Frames"
    bl_icon = "FULLSCREEN_EXIT"

    node_type = "resize_frames"
    node_version = 1
    inputs_def = (("frames", "Frames", "frames", False),)
    input_tips = {"frames": "The frames to resize: Pick Frames, Media photos, Transform Frames or Combine Frames"}
    params_def = (
        ("long_side", "Long Side", "int",
         dict(default=1920, min=64, max=16384, subtype="PIXEL",
              description="Long Side mode: the long side of every frame in pixels (aspect ratio kept)")),
        ("width", "Width", "int",
         dict(default=1920, min=64, max=16384, subtype="PIXEL", description="Size mode: width of the frames")),
        ("height", "Height", "int",
         dict(default=1080, min=64, max=16384, subtype="PIXEL", description="Size mode: height of the frames")),
        ("jpeg_quality", "JPEG Quality", "int",
         dict(default=95, min=50, max=100, description="JPEG quality of the written frames")),
    )
    outputs_def = (("frames", "Frames", "frames"),)
    output_tips = {"frames": "The resized frames, one folder per capture, same captures and frame names (extension "
                             "of the Format). A start focal (EXIF, intrinsics) follows the new geometry. Available "
                             "once baked"}
    required_inputs = ("frames",)

    mode: bpy.props.EnumProperty(
        name="Mode", default="LONG_SIDE", update=_resize_mode_changed, description="How the target size is given",
        items=[("LONG_SIDE", "Long Side", "Scale every frame so its long side has Long Side pixels"),
               ("SIZE", "Size", "Bring every frame to Width × Height")])
    crop: bpy.props.BoolProperty(
        name="Crop to Fill", default=True, update=on_change,
        description="Size mode: scale to cover Width × Height and cut the overflow off evenly on both sides, so "
                    "every frame is exactly that size. Off: scale to fit inside, nothing cut off (one side may be "
                    "shorter)")
    match_orientation: bpy.props.BoolProperty(
        name="Match Orientation", default=True, update=on_change,
        description="Size mode: swap Width and Height for frames whose orientation (portrait / landscape) differs, "
                    "so a landscape photo isn't cropped to a portrait strip")
    no_enlarge: bpy.props.BoolProperty(
        name="Do Not Enlarge", default=True, update=on_change,
        description="Never scale a frame up: smaller frames keep their size (cropped to the target with Crop to "
                    "Fill)")

    def hashed_settings(self, values):
        s = super().hashed_settings(values)
        s.update(mode=self.mode, no_enlarge=self.no_enlarge)
        if self.mode == "LONG_SIDE":
            s.pop("width", None), s.pop("height", None)
        else:
            s.pop("long_side", None)
            s.update(crop=self.crop, match_orientation=self.match_orientation)
        return s

    def sync_sockets(self):
        super().sync_sockets()
        for sock in self.inputs:
            want = {"long_side": self.mode == "LONG_SIDE", "width": self.mode == "SIZE",
                    "height": self.mode == "SIZE"}.get(sock.identifier)
            if want is not None and sock.enabled != want:
                sock.enabled = want

    def convert_inputs(self, inputs):
        h = inputs["frames"]
        if (h.get("space") or {}).get("kind", "raw") != "raw":
            raise NodeError("resize raw frames, before Undistort")
        if h.get("ready") and not h.get("captures"):
            raise NodeError("the connected Frames are empty")
        return inputs

    def preview(self, inputs, values):
        s = self.hashed_settings(values)
        info = {}
        for c in inputs["frames"]["captures"]:
            n = len(c.get("names", []))
            if c.get("width") and c.get("height"):
                _k, _sw, (_x, _y, w, h) = resize_geometry(c["width"], c["height"], s)
                info[c["id"]] = f"{n} frames, {c['width']}×{c['height']} → {w}×{h}"
            else:
                info[c["id"]] = f"{n} frames"
        return info

    def draw_settings(self, context, layout):
        self.draw_format(layout)
        layout.prop(self, "mode", expand=True)
        if self.mode == "SIZE":
            row = layout.row(align=True)
            row.prop(self, "crop", toggle=True)
            row.prop(self, "match_orientation", toggle=True)
        layout.prop(self, "no_enlarge")


CLASSES = [SplattingFrameScoresNode, SplattingPickFramesNode, SplattingCombineFramesNode,
           SplattingTransformFramesNode, SplattingResizeFramesNode]
