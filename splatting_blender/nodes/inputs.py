"""Media node (BLENDER_PLAN.md §7, Input & frames)."""

from __future__ import annotations

import bpy

from .. import prefs as P
from ..core import media as M
from ..engine import NodeError
from .base import SplattingNode, on_change


class SplattingMediaNode(SplattingNode, bpy.types.Node):
    """One input: a video, a photo, or a folder of videos/photos"""

    bl_idname = "SplattingMediaNode"
    bl_label = "Media"
    bl_icon = "FILE_MOVIE"

    node_type = "media"
    kind = "LIGHT"
    outputs_def = (("media", "Media", "media"),)

    source: bpy.props.EnumProperty(
        name="Source", items=[("FILE", "File", "A video or a photo"), ("FOLDER", "Folder", "Every video and photo in a folder")],
        default="FILE", update=on_change)
    filepath: bpy.props.StringProperty(name="File", subtype="FILE_PATH", update=on_change)
    dirpath: bpy.props.StringProperty(name="Folder", subtype="DIR_PATH", update=on_change)
    recursive: bpy.props.BoolProperty(name="Include sub-folders", default=False, update=on_change)

    def path(self) -> str:
        raw = self.filepath if self.source == "FILE" else self.dirpath
        if not raw:
            raise NodeError("choose a file" if self.source == "FILE" else "choose a folder")
        return bpy.path.abspath(raw).rstrip("\\/") or raw

    def _scan(self):
        try:
            return M.scan(self.path(), recursive=self.source == "FOLDER" and self.recursive)
        except M.MediaError as e:
            raise NodeError(str(e)) from e

    def hashed_settings(self, values) -> dict:
        # The files' identity (name, size, modified time), not where they live: moving media keeps bakes.
        return dict(captures=[[c["id"], c["sig"]] for c in self._scan()])

    def compute(self, inputs, values):
        caps = self._scan()
        ffprobe = P.tool("ffprobe")
        info = {}
        for c in caps:
            c.pop("sig", None)
            if c["kind"] == "video":
                if not ffprobe:
                    raise NodeError("ffprobe not found: set it in the add-on preferences")
                try:
                    c["probe"] = M.probe_video(ffprobe, c["path"])
                except M.MediaError as e:
                    raise NodeError(str(e)) from e
                if c["probe"]["hdr"]:
                    info[f"_hdr_{c['id']}"] = f"⚠ {c['id']} is HDR ({c['probe']['color_transfer']}): colours may look flat"
            info[c["id"]] = M.describe(c)
        return {"media": dict(type="media", captures=caps)}, info

    def draw_settings(self, context, layout):
        layout.prop(self, "source", expand=True)
        if self.source == "FILE":
            layout.prop(self, "filepath", text="")
        else:
            layout.prop(self, "dirpath", text="")
            layout.prop(self, "recursive")


CLASSES = [SplattingMediaNode]
