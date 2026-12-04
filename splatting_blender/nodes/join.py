"""Join (BLENDER_PLAN.md §7 Utility): any number of Frames, Cameras or Points into one, like Geometry Nodes' Join
Geometry. Type picks the sockets (as Random Value and Switch do). Frames and Cameras join instantly in Blender;
Points are written into one new file by a worker (baked)."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from ..core import coords as CO
from ..engine import NodeError
from .base import SplattingNode, on_change
from .cameras import with_keep
from .points import keep_mask

TYPES = [("FRAMES", "Frames", "Captures of every input, each its own capture (picked video frames, photos)"),
         ("CAMERAS", "Cameras", "Frames kept by any input, from one model (e.g. photos + every 3rd video frame)"),
         ("POINTS", "Points", "All points in one file, with Source = which input each came from (baked)")]
SOCKET = {"FRAMES": "frames", "CAMERAS": "cameras", "POINTS": "points"}


def join_frames(handles: list[dict]) -> tuple[dict, dict]:
    caps, info, spaces = [], {}, []
    for h in handles:
        spaces.append(h.get("space") or {"kind": "raw"})
        root = Path(h.get("bake_dir") or "")
        for c in h.get("captures", []):
            # Each input has its own bake folder: make the image folder absolute.
            caps.append(dict(c, dir=str(root / c["dir"])))
            info[c["id"]] = f"{len(c.get('names', []))} frames"
    if any(s != spaces[0] for s in spaces[1:]):
        raise NodeError("the inputs are in different spaces (raw / undistorted): join before Undistort")
    ids = [c["id"] for c in caps]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise NodeError(f"{dup[0]} comes in twice")
    if not caps:
        raise NodeError("the connected Frames are empty")
    return dict(type="frames", space=spaces[0], captures=caps), info


def join_cameras(handles: list[dict]) -> tuple[dict, dict]:
    """The frames any input keeps (Filter Cameras of one model), as one kept-frame mask over that model."""
    src = {h.get("source", h["hash"]) for h in handles}
    if len(src) > 1:
        raise NodeError("the Cameras come from different models (or bakes): Join takes frames of one model, "
                        "e.g. Filter Cameras outputs of the same Cameras")
    m0 = CO.matrix(handles[0])
    if any(not np.allclose(CO.matrix(h), m0) for h in handles[1:]):
        raise NodeError("the Cameras are in different coordinates: Align / Scale after Join")
    first = handles[0]
    try:
        with np.load(Path(first.get("bake_dir") or "") / first["file"]) as z:
            n = len(z["names"])
    except (OSError, KeyError) as e:
        raise NodeError(f"can't read the cameras: {e}") from e
    keep = np.zeros(n, bool)
    for h in handles:
        k = keep_mask(h)
        keep |= np.ones(n, bool) if k is None else k
    info = {"kept": f"{int(keep.sum()):,} of {n:,} frames"}
    for i, h in enumerate(handles):
        k = keep_mask(h)
        info[f"input {i + 1}"] = f"{n if k is None else int(k.sum()):,} frames"
    return with_keep(first, keep), info


class SplattingJoinNode(SplattingNode, bpy.types.Node):
    """Join any number of Frames, Cameras or Points into one (Type picks which). Frames: every input's captures,
    each its own COLMAP camera. Cameras: the frames any input keeps, from one model (photos + every 3rd video
    frame). Points: one points file with Source = which input each point came from"""

    bl_idname = "SplattingJoinNode"
    bl_label = "Join"
    bl_icon = "SELECT_EXTEND"

    node_type = "join"
    node_version = 1
    inputs_def = (("frames", "Frames", "frames", True), ("cameras", "Cameras", "cameras", True),
                  ("points", "Points", "points", True))
    input_tips = {"frames": "Any number of Frames: Pick Frames outputs, Media photos, other Joins",
                  "cameras": "Any number of Cameras of one model (Filter Cameras outputs)",
                  "points": "Any number of Points (link order = Source 0, 1, 2, …), from one model or aligned"}
    outputs_def = (("frames", "Frames", "frames"), ("cameras", "Cameras", "cameras"), ("points", "Points", "points"),
                   ("source", "Source", "array"))
    output_tips = {"frames": "All captures of the inputs, in link order",
                   "cameras": "The model with the frames any input keeps",
                   "points": "All the points in one file; reprojection error, views and angle kept where the "
                             "input had them (tracks dropped)",
                   "source": "Which input each point came from (0 = first link): Compare → Filter Points takes "
                             "one back out"}
    hashed_props = ("data_type",)

    def _sync_type(self, context):
        self.sync_sockets()
        on_change(self, context)

    data_type: bpy.props.EnumProperty(name="Type", default="FRAMES", update=_sync_type, items=TYPES)

    @property
    def kind(self):
        return "BAKED" if self.data_type == "POINTS" else "LIGHT"

    @property
    def required_inputs(self):
        return (SOCKET[self.data_type],)

    def sync_sockets(self):
        super().sync_sockets()
        sid = SOCKET[self.data_type]
        for s in self.inputs:
            s.enabled = s.identifier == sid
        for s in self.outputs:
            s.enabled = s.identifier == sid or (s.identifier == "source" and sid == "points")

    def draw_settings(self, context, layout):
        layout.prop(self, "data_type", text="")

    def compute(self, inputs, values):
        handles = [h for h in inputs.get(SOCKET[self.data_type]) or [] if h]
        if not handles:
            raise NodeError("connect one or more inputs")
        if self.data_type == "FRAMES":
            out, info = join_frames(handles)
            return {"frames": out}, info
        out, info = join_cameras(handles)
        return {"cameras": out}, info


def replace_with_join(old, data_type: str):
    """Swap a saved Combine Frames / Merge Points node for a Join of `data_type`, links and name kept."""
    tree, sid = old.id_data, SOCKET[data_type]
    ins = [l.from_socket for s in old.inputs if s.identifier == sid
           for l in sorted(s.links, key=lambda l: l.multi_input_sort_id)]
    outs = [(s.identifier, l.to_socket) for s in old.outputs for l in s.links]
    name, label, loc, parent = old.name, old.label, old.location.copy(), old.parent
    tree.nodes.remove(old)
    j = tree.nodes.new("SplattingJoinNode")
    j.data_type = data_type
    j.name, j.label, j.location, j.parent = name, label, loc, parent
    for f in ins:
        tree.links.new(f, j.inputs[sid])
    for out_id, to in outs:
        tree.links.new(j.outputs[out_id], to)
    return j


class _Legacy(SplattingNode):
    """A node type Join replaced: registered only so saved trees load, then swapped for a Join."""

    join_type = ""  # not in the Add menu
    _creating = False

    def init(self, context):
        # A node can't remove itself while Blender creates it: the swap waits for the next socket sync.
        type(self)._creating = True
        try:
            super().init(context)
        finally:
            type(self)._creating = False

    def sync_sockets(self):
        if self._creating:
            super().sync_sockets()
        else:
            replace_with_join(self, self.join_type)


class SplattingCombineFramesNode(_Legacy, bpy.types.Node):
    bl_idname, bl_label, node_type, kind, join_type = "SplattingCombineFramesNode", "Combine Frames", \
        "combine_frames", "LAZY", "FRAMES"
    inputs_def = (("frames", "Frames", "frames", True),)
    outputs_def = (("frames", "Frames", "frames"),)


class SplattingMergePointsNode(_Legacy, bpy.types.Node):
    bl_idname, bl_label, node_type, join_type = "SplattingMergePointsNode", "Merge Points", "merge_points", "POINTS"
    inputs_def = (("points", "Points", "points", True),)
    outputs_def = (("points", "Points", "points"), ("source", "Source", "array"))


CLASSES = [SplattingJoinNode, SplattingCombineFramesNode, SplattingMergePointsNode]
