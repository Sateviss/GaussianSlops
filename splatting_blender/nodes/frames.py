"""Frame scores → Pick frames → Write frames (BLENDER_PLAN.md §7, Input & frames)."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from ..core.frames import sample_sharpest, sample_uniform
from ..engine import NodeError
from .base import SplattingNode, on_change

_scores_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def load_scores(path: Path):
    key = str(path)
    if key not in _scores_cache:
        try:
            with np.load(path) as z:
                _scores_cache[key] = (z["times"], z["scores"])
        except OSError as e:
            raise NodeError(f"can't read {path.name}: {e}") from e
    return _scores_cache[key]


class SplattingFrameScoresNode(SplattingNode, bpy.types.Node):
    """Decode each video once and score every frame's sharpness (no pixels kept)"""

    bl_idname = "SplattingFrameScoresNode"
    bl_label = "Frame scores"
    bl_icon = "SEQ_HISTOGRAM"

    node_type = "frame_scores"
    inputs_def = (("media", "Media", "media", True),)
    outputs_def = (("scores", "Frame scores", "frame_scores"),)
    required_inputs = ("media",)
    perf_props = (("decoder_threads", "decoder_threads"),)

    decoder_threads: bpy.props.IntProperty(name="Decoder threads", default=0, min=0, max=64)


class SplattingPickFramesNode(SplattingNode, bpy.types.Node):
    """Keep the sharpest frame per 1/N s (or evenly spaced frames for 4D shots)"""

    bl_idname = "SplattingPickFramesNode"
    bl_label = "Pick frames"
    bl_icon = "SEQ_STRIP_DUPLICATE"

    node_type = "pick_frames"
    kind = "LIGHT"
    inputs_def = (("scores", "Frame scores", "frame_scores", False),)
    params_def = (
        ("fps", "Frames per second", "float",
         dict(default=5.0, min=0.1, soft_min=1.0, soft_max=30.0, precision=1,
              description="Frames to keep per second of video")),
        ("blur_ratio", "Blur ratio", "float",
         dict(default=0.6, min=0.0, max=1.0,
              description="A frame is blurry when its sharpness is below this × the median of its neighbours "
                          "(Sharpest mode)")),
        ("window", "Window", "int",
         dict(default=31, min=5, soft_max=121, description="Neighbourhood (video frames) for the local median, odd")),
        ("start", "Start", "float", dict(default=0.0, min=0.0, unit="TIME_ABSOLUTE")),
        ("end", "End", "float", dict(default=0.0, min=0.0, unit="TIME_ABSOLUTE",
                                     description="0 = to the end of the video")),
    )
    outputs_def = (("frames", "Frame list", "frame_list"),)
    required_inputs = ("scores",)
    hashed_props = ("mode",)

    mode: bpy.props.EnumProperty(
        name="Mode", default="SHARPEST", update=on_change,
        items=[("SHARPEST", "Sharpest", "Drop blurry frames, keep the sharpest per interval (static scenes)"),
               ("UNIFORM", "Uniform", "Even time steps, blur ignored (4D shots)")])

    def compute(self, inputs, values):
        scores = inputs["scores"]
        fps, start, end = values["fps"], values["start"], values["end"]
        if fps <= 0:
            raise NodeError("frames per second must be above 0")
        out, info = [], {}
        for c in scores["captures"]:
            t, s = load_scores(Path(scores["bake_dir"]) / c["scores"])
            if self.mode == "SHARPEST":
                sharp, kept = sample_sharpest(t, s, fps, values["blur_ratio"], values["window"], start, end)
                blurry = int((~sharp).sum())
            else:
                kept, blurry = sample_uniform(t, fps, start, end), 0
            dur = (min(end, float(t[-1])) if end > 0 else float(t[-1])) - start
            rate = len(kept) / dur if dur > 0 else 0.0
            keep = {k: v for k, v in c.items() if k not in ("scores", "plot", "decoded_frames")}
            out.append(dict(keep, indices=kept.tolist(), times=t[kept].round(4).tolist()))
            info[c["id"]] = f"{len(kept)} of {len(t)} frames ({rate:.1f}/s)" + (f", {blurry} blurry" if blurry else "")
        if not any(c["indices"] for c in out):
            raise NodeError("no frames picked: check the time range and blur ratio")
        return {"frames": dict(type="frame_list", captures=out)}, info

    def draw_settings(self, context, layout):
        layout.prop(self, "mode", expand=True)


class SplattingWriteFramesNode(SplattingNode, bpy.types.Node):
    """Write only the picked frames as JPEGs"""

    bl_idname = "SplattingWriteFramesNode"
    bl_label = "Write frames"
    bl_icon = "IMAGE_DATA"

    node_type = "write_frames"
    inputs_def = (("frames", "Frame list", "frame_list", False),)
    outputs_def = (("frames", "Frames", "frames"),)
    required_inputs = ("frames",)
    params_def = (("jpeg_quality", "JPEG quality", "int", dict(default=95, min=50, max=100)),)
    perf_props = (("decoder_threads", "decoder_threads"),)

    decoder_threads: bpy.props.IntProperty(name="Decoder threads", default=0, min=0, max=64)


CLASSES = [SplattingFrameScoresNode, SplattingPickFramesNode, SplattingWriteFramesNode]
