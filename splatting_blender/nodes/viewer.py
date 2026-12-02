"""Viewer node: shows whatever is plugged in (BLENDER_PLAN.md §7 Utility).

Raster-like handles go to the Image Editor with an item slider: Frames → the images; Video Frames and Media →
frames grabbed with ffmpeg; Arrays → the worker's plots when it made some. Arrays and numbers are
also summarised on the node. Cameras / Points / Splats come with their milestones.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import bpy

from .. import engine
from .. import prefs as P
from ..core import arrays
from .base import SplattingNode

IMAGE_NAME = "Splatting Viewer"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _root(h: dict, c: dict) -> Path:
    return Path(h.get("bake_dir") or "")


def items(h: dict | None) -> list[tuple[str, str, object]]:
    """(label, kind, payload): kind 'file' → path, 'video' → (video path, seconds)."""
    if not h:
        return []
    t = h.get("type")
    out = []
    if t == "frames":
        for c in h.get("captures", []):
            d = _root(h, c) / c["dir"]
            out += [(f"{c['id']}/{n}", "file", d / n) for n in c.get("names", [])]
    elif t == "array":
        out = [(g["id"], "file", _root(h, g) / g["plot"]) for g in h.get("groups", []) if g.get("plot")]
    elif t == "video_frames":
        for c in h.get("captures", []):
            dur = float(c.get("probe", {}).get("duration") or 0)
            out += [(f"{c['id']} · {s:.0f} s", "video", (c["path"], float(s))) for s in range(int(dur) + 1)]
    elif t == "media":
        for c in h.get("captures", []):
            if c["kind"] == "photos":
                out += [(f"{c['id']}/{f}", "file", Path(c["dir"]) / f) for f in c["files"]]
            else:
                dur = float(c.get("probe", {}).get("duration") or 0)
                out += [(f"{c['id']} · {s:.0f} s", "video", (c["path"], float(s))) for s in range(int(dur) + 1)]
    return out


def grab_frame(video: str, seconds: float) -> Path | None:
    ffmpeg = P.tool("ffmpeg")
    if not ffmpeg:
        return None
    key = hashlib.sha1(f"{video}|{seconds:.4f}".encode()).hexdigest()[:16]
    out = Path(bpy.app.tempdir or ".") / "splatting_viewer" / f"{key}.jpg"
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-v", "error", "-ss", f"{seconds:.4f}", "-i", video, "-frames:v", "1",
                        "-vf", "scale='min(1600,iw)':-2", "-q:v", "3", "-y", str(out)],
                       capture_output=True, timeout=60, creationflags=_NO_WINDOW)
    return out if out.is_file() else None


def show_image(path: Path) -> None:
    img = bpy.data.images.get(IMAGE_NAME)
    if img is None:
        img = bpy.data.images.load(str(path), check_existing=False)
        img.name = IMAGE_NAME
    elif bpy.path.abspath(img.filepath) != str(path):
        img.filepath = str(path)
        img.reload()
    wm = bpy.context.window_manager
    for w in wm.windows if wm else []:
        for a in w.screen.areas:
            if a.type == "IMAGE_EDITOR":
                a.spaces.active.image = img
                a.tag_redraw()


def refresh(node) -> str:
    """Show the node's current item. Returns its label (or a reason it can't)."""
    h = engine.result(node).inputs.get("data")
    its = items(h)
    if not its:
        return "nothing to show" if h is None or h.get("ready") else "input not baked yet"
    label, kind, payload = its[max(0, min(node.index, len(its) - 1))]
    path = payload if kind == "file" else grab_frame(*payload)
    if path is None or not Path(path).is_file():
        return f"missing: {label}"
    show_image(Path(path))
    return label


def _on_index(self, context):
    refresh(self)


class SplattingViewerNode(SplattingNode, bpy.types.Node):
    """Show the connected data: images in the Image Editor"""

    bl_idname = "SplattingViewerNode"
    bl_label = "Viewer"
    bl_icon = "HIDE_OFF"

    node_type = "viewer"
    kind = "LAZY"
    inputs_def = (("data", "Data", "any", False),)
    input_tips = {"data": "Anything: images go to the Image Editor, Arrays and numbers are summarised here"}

    index: bpy.props.IntProperty(name="Item", default=0, min=0, update=_on_index,
                                 description="Which frame or plot to show in the Image Editor")
    follow_timeline: bpy.props.BoolProperty(name="Follow Timeline", default=False,
                                            description="Step through the items with the timeline: "
                                                        "item = current frame − scene start frame")

    def hashed_settings(self, values):
        return {}

    def compute(self, inputs, values):
        return {}, {}

    def draw_settings(self, context, layout):
        h = engine.result(self).inputs.get("data")
        its = items(h)
        if h is None:
            layout.label(text="connect anything", icon="INFO")
            return
        if "value" in h:
            v = h["value"]
            layout.label(text=f"{h.get('type')}: {v:.6g}" if isinstance(v, float) else f"{h.get('type')}: {v}")
            return
        layout.label(text=f"{h.get('type')}: {len(its)} item{'s' if len(its) != 1 else ''}")
        if not h.get("ready"):
            layout.label(text="input not baked yet", icon="TIME")
            return
        if arrays.is_array(h):
            col = layout.column(align=True)
            try:
                for line in arrays.summary(h)[:12]:
                    col.label(text=line)
            except arrays.ArrayError as e:
                col.label(text=str(e), icon="ERROR")
            if not its:
                return
        row = layout.row(align=True)
        row.prop(self, "index", slider=False)
        row.label(text=f"/ {max(len(its) - 1, 0)}")
        layout.prop(self, "follow_timeline")
        if its:
            layout.label(text=its[max(0, min(self.index, len(its) - 1))][0])
        op = layout.operator("splatting.viewer_show", text="Show in Image Editor", icon="IMAGE")
        op.tree, op.node = self.id_data.name, self.name

    def draw_status(self, context, layout, full):
        pass


_last_sig: dict = {}


def refresh_viewers():
    """Called from the timer: re-show a viewer when its input changed (e.g. a bake just finished)."""
    for tree in engine.splatting_trees():
        for n in tree.nodes:
            if n.bl_idname != SplattingViewerNode.bl_idname:
                continue
            h = engine.result(n).inputs.get("data")
            sig = (h or {}).get("hash"), bool((h or {}).get("ready")), n.index
            key = n.as_pointer()
            if _last_sig.get(key) != sig:
                _last_sig[key] = sig
                if h and h.get("ready"):
                    refresh(n)


@bpy.app.handlers.persistent
def on_frame_change(scene, depsgraph=None):
    for tree in engine.splatting_trees():
        for n in tree.nodes:
            if n.bl_idname == SplattingViewerNode.bl_idname and n.follow_timeline:
                i = max(0, scene.frame_current - scene.frame_start)
                if n.index != i:
                    n.index = i


CLASSES = [SplattingViewerNode]
