"""Media node (BLENDER_PLAN.md §7, Input & frames)."""

from __future__ import annotations

import os

import bpy

from .. import engine
from .. import prefs as P
from ..core import media as M
from ..core.hashing import output_hash, stable_hash
from ..engine import NodeError
from .base import SplattingNode, on_change


_scans: dict[int, tuple] = {}


class SplattingMediaNode(SplattingNode, bpy.types.Node):
    """One input: a video, a photo, or a folder of videos/photos. Videos go on to Frame Scores; photos are
    Frames already"""

    bl_idname = "SplattingMediaNode"
    bl_label = "Media"
    bl_icon = "FILE_MOVIE"

    node_type = "media"
    kind = "LIGHT"
    outputs_def = (("videos", "Videos", "media"), ("photos", "Photos", "frames"))
    output_tips = {
        "videos": "Every video found, with its ffprobe info (size, fps, duration, rotation). Goes to Frame Scores",
        "photos": "Every photo found, as Frames (one capture per folder). Goes straight to a Join of Frames",
    }

    source: bpy.props.EnumProperty(
        name="Source", items=[("FILE", "File", "A video or a photo"), ("FOLDER", "Folder", "Every video and photo in a folder")],
        default="FILE", update=on_change, description="Read one file or a whole folder")
    filepath: bpy.props.StringProperty(
        name="File", subtype="FILE_PATH", update=on_change,
        description="A video or a photo. Bakes follow the file's name, size and date, not its location, so "
                    "moving it keeps them")
    dirpath: bpy.props.StringProperty(
        name="Folder", subtype="DIR_PATH", update=on_change,
        description="A folder of videos and/or photos: one capture per video, one per folder of photos")
    recursive: bpy.props.BoolProperty(name="Include Subfolders", default=False, update=on_change,
                                      description="Also read the folders inside the chosen folder")

    def path(self) -> str:
        raw = self.filepath if self.source == "FILE" else self.dirpath
        if not raw:
            raise NodeError("choose a file" if self.source == "FILE" else "choose a folder")
        # Absolute: workers run in their bake folder, so a path relative to Blender's cwd wouldn't resolve.
        return os.path.abspath(bpy.path.abspath(raw)).rstrip("\\/") or raw

    def _scan(self):
        """Captures in the chosen file/folder; scanned once per tree evaluation (hash, outputs, compute)."""
        key = (engine.generation(), self.source, self.filepath, self.dirpath, self.recursive)
        hit = _scans.get(self.as_pointer())
        if hit and hit[0] == key:
            return [dict(c) for c in hit[1]]
        try:
            caps = M.scan(self.path(), recursive=self.source == "FOLDER" and self.recursive)
        except M.MediaError as e:
            raise NodeError(str(e)) from e
        _scans[self.as_pointer()] = (key, caps)
        return [dict(c) for c in caps]

    def hashed_settings(self, values) -> dict:
        # The files' identity (name, size, modified time), not where they live: moving media keeps bakes.
        return dict(captures=[[c["id"], c["sig"]] for c in self._scan()])

    def output_hash(self, node_hash, sid):
        # Each output hashes only its own files: a photo added to the folder doesn't re-score the videos.
        kind = "video" if sid == "videos" else "photos"
        try:
            caps = [[c["id"], c["sig"]] for c in self._scan() if c["kind"] == kind]
        except NodeError:
            return output_hash(node_hash, sid)
        return output_hash(stable_hash([self.node_type, self.node_version, caps]), sid)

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
        videos = [c for c in caps if c["kind"] == "video"]
        # Photos as Frames: absolute folder per capture, file names as frame names, raw (distorted) space.
        photos = [dict(id=c["id"], kind="photos", dir=c["dir"], names=c["files"]) for c in caps if c["kind"] == "photos"]
        return {"videos": dict(type="media", captures=videos),
                "photos": dict(type="frames", space={"kind": "raw"}, captures=photos)}, info

    def draw_settings(self, context, layout):
        layout.prop(self, "source", expand=True)
        if self.source == "FILE":
            layout.prop(self, "filepath", text="")
        else:
            layout.prop(self, "dirpath", text="")
            layout.prop(self, "recursive")


CLASSES = [SplattingMediaNode]
