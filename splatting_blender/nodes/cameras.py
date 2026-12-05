"""Model editing (BLENDER_PLAN.md §7): Find Lost Cameras, Register Images, Detect Markers, Align, Scale.

Ref: notebooks/01_video_to_sparse.py §6c (lost cameras), §7 (orientation), §8 (scale from ArUco markers).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import bpy
import numpy as np

from ..core import arrays
from ..core import coords as CO
from ..core.sfm import (auto_upright, camera_jumps, capture_groups, format_ranges, marker_sides, parse_ids,
                        parse_ranges, scene_size, tag_frame)
from .. import engine
from ..engine import NodeError
from ..sockets import legacy_socket
from .base import SplattingNode, on_change
from .points import camera_arrays, keep_mask, points_file

# Sockets of removed parameters stay registered, so trees saved with them load with readable values that
# sync_sockets migrates (an unregistered socket class loads as NodeSocketUndefined, its value gone).
for _kind, _owner in (("int", "select_cameras_every"), ("int", "select_cameras_offset"), ("float", "scale_size_mm")):
    legacy_socket(_kind, owner=_owner)


def load_cameras(h: dict) -> dict:
    """Names and centres of the (kept) frames."""
    return camera_arrays(h, ("names", "C"))


class SplattingFindLostCamerasNode(SplattingNode, bpy.types.Node):
    """Frames the mapper placed far from where they belong (the global mapper places frames that saw almost
    nothing anyway, some thousands of units away): Jump from the neighbouring frames and Points Seen, as Arrays
    on the Cameras. Compare them into a Selection of lost frames"""

    bl_idname = "SplattingFindLostCamerasNode"
    bl_label = "Find Lost Cameras"
    bl_icon = "VIEW_CAMERA"

    kind = "LIGHT"
    node_type = "find_lost_cameras"
    node_version = 1
    inputs_def = (("cameras", "Cameras", "cameras", False), ("points", "Points", "points", False))
    input_tips = {"cameras": "A mapper's Cameras",
                  "points": "Optional, for Points Seen: Points with tracks from the same model (a mapper's, or "
                            "Filter Points of them: then only the kept points count)"}
    params_def = (("window", "Neighbours", "int",
                   dict(default=10, min=1, soft_max=60,
                        description="Frames on each side of a video frame whose median centre it is compared "
                                    "with (10 = 2 s at 5 fps)")),)
    outputs_def = (("jump", "Jump", "array"), ("seen", "Points Seen", "array"))
    output_tips = {
        "jump": "Per frame, as a share of the scene size (largest side of the 1st–99th percentile box of the camera "
                "centres): video frames: distance from the median centre of their neighbouring frames; photos: "
                "distance outside that box. Large on lost frames, but also where the walk speeds up or turns: combine "
                "with Points Seen (Boolean Math), e.g. Jump > 0.1 and Points Seen < 200",
        "seen": "Per frame, how many 3D points it observes (needs Points). Frames with almost none are guesses",
    }
    required_inputs = ("cameras",)

    def compute(self, inputs, values):
        cams, pts = inputs["cameras"], inputs.get("points")
        z = load_cameras(cams)
        names, centres = z["names"], z["C"].astype(np.float64)
        groups = capture_groups(names)
        ordered = {c["id"] for c in cams.get("captures", []) if c.get("kind") == "video"}
        jump = camera_jumps(centres, groups, ordered, int(values["window"]))
        split = lambda a: [a[s:e] for _c, s, e in groups]  # noqa: E731
        group_defs = [dict(id=c) for c, _s, _e in groups]
        outs = {"jump": arrays.make(cams["hash"], group_defs, split(jump))}
        info = {"frames": f"{len(names):,} · scene size {scene_size(centres):.3g} model units",
                "jump": f"median {np.median(jump):.3f} · {int((jump > 0.1).sum())} frames > 0.1"}
        if pts:
            root = lambda x: (x.get("coords") or {}).get("root")  # noqa: E731
            if root(pts) != root(cams):
                raise NodeError("the Points come from another model than the Cameras")
            try:
                with np.load(points_file(pts)) as pz:
                    track, views = pz["track"], pz["views"]
            except (OSError, KeyError):
                raise NodeError("these Points carry no tracks: bake the mapper again to store them") from None
            keep = keep_mask(pts)
            if keep is not None:
                track = track[np.repeat(keep, views)]
            seen = np.bincount(track, minlength=len(names)).astype(np.int64)
            outs["seen"] = arrays.make(cams["hash"], group_defs, split(seen))
            info["points seen"] = f"median {np.median(seen):.0f} · {int((seen < 20).sum())} frames < 20"
        elif self.outputs["seen"].is_linked:
            raise NodeError("connect Points for Points Seen")
        return outs, info


class SplattingPickCamerasNode(SplattingNode, bpy.types.Node):
    """Frames picked by hand, as a Selection on the Cameras: typed frame numbers (the Viewer's Item numbers), or
    added from the 3D view (frustums selected in Edit Mode, or the frame Look Through Camera shows). Feed it to
    Register Images to register those frames again or remove them"""

    bl_idname = "SplattingPickCamerasNode"
    bl_label = "Pick Cameras"
    bl_icon = "RESTRICT_SELECT_OFF"

    kind = "LIGHT"
    node_type = "pick_cameras"
    node_version = 1
    inputs_def = (("cameras", "Cameras", "cameras", False),)
    input_tips = {"cameras": "The Cameras to pick from (frame numbers count in their order, as the Viewer's Item)"}
    outputs_def = (("selection", "Selection", "array"),)
    output_tips = {"selection": "True on the picked frames: into Register Images' Selection, or Boolean Math with "
                                "Find Lost Cameras' measures"}
    required_inputs = ("cameras",)
    hashed_props = ("frames",)

    frames: bpy.props.StringProperty(
        name="Frames", default="", update=on_change,
        description="Frame numbers and ranges, e.g. \"12, 40-55\" (the Viewer's Item numbers with only these "
                    "Cameras linked)")

    def compute(self, inputs, values):
        cams = inputs["cameras"]
        names = load_cameras(cams)["names"]
        try:
            picks = parse_ranges(self.frames)
        except ValueError as e:
            raise NodeError(str(e)) from e
        over = [k for k in picks if k >= len(names)]
        if over:
            raise NodeError(f"frame {over[0]} is past the last one ({len(names) - 1})")
        sel = np.zeros(len(names), bool)
        sel[picks] = True
        groups = capture_groups(names)
        outs = {"selection": arrays.make(cams["hash"], [dict(id=c) for c, _s, _e in groups],
                                         [sel[a:b] for _c, a, b in groups])}
        shown = ", ".join(str(names[k]) for k in picks[:3]) + (" …" if len(picks) > 3 else "")
        return outs, {"picked": f"{len(picks)} of {len(names):,} frames" + (f": {shown}" if picks else "")}

    def draw_settings(self, context, layout):
        layout.prop(self, "frames")
        row = layout.row(align=True)
        for source, text, icon in (("FRUSTUMS", "Selected Frustums", "EDITMODE_HLT"),
                                   ("SHOWN", "Shown Frame", "OUTLINER_OB_CAMERA")):
            op = row.operator("splatting.pick_cameras_add", text=text, icon=icon)
            op.tree, op.node, op.source = self.id_data.name, self.name, source


def with_keep(cams: dict, keep: np.ndarray) -> dict:
    """These Cameras with a kept-frame mask over their file (all frames, whatever was selected before)."""
    tag = hashlib.sha1(f"{cams['hash']}|{np.packbits(keep).tobytes().hex()}".encode()).hexdigest()[:16]
    out = {k: v for k, v in cams.items() if k not in ("hash", "ready", "domain", "aliases")}
    src = cams.get("source", cams["hash"])  # the unselected Cameras the mask runs over
    out.update(n=int(keep.sum()), source=src, keep=dict(type="array", domain=src, dtype="bool",
                                                        hash=f"keep_{tag}", groups=[dict(id="all", n=len(keep))],
                                                        values=[keep]))
    return out


class SplattingSelectCamerasNode(SplattingNode, bpy.types.Node):
    """Keep the frames the Selection marks: e.g. Index → Math Modulo 3 → Compare = 0 for every 3rd frame of each
    capture, Capture Selection for some captures (Boolean Math And combines them), Random Value, Pick Cameras. Instant: the same Cameras with a
    kept-frame mask (like Filter Points), which the Viewer and every node reading Cameras honour; baked nodes work
    on the model with only those frames"""

    bl_idname = "SplattingSelectCamerasNode"
    bl_label = "Filter Cameras"
    bl_icon = "FILTER"

    kind = "LIGHT"
    node_type = "select_cameras"
    node_version = 3  # 2: every N-th / offset / invert are Index → Math → Compare (→ Boolean Math) nodes
    # 3: Captures is a Capture Selection node
    inputs_def = (("cameras", "Cameras", "cameras", False), ("selection", "Selection", "array", False))
    array_inputs = {"selection": "cameras"}
    input_tips = {"cameras": "The Cameras to take frames from",
                  "selection": "Frames to keep (true/false per frame, measured on these Cameras), e.g. Index → "
                               "Math Modulo 3 → Compare = 0 (every 3rd frame of each capture), Capture Selection, "
                               "Random Value, Pick Cameras, or Find Lost Cameras → Compare → Boolean Math Not. "
                               "A Boolean keeps all (true) or none (false). Unlinked: all"}
    outputs_def = (("cameras", "Cameras", "cameras"),)
    output_tips = {"cameras": "The kept frames. Arrays measured on the input Cameras don't fit these: measure "
                              "again, or select first"}
    required_inputs = ("cameras",)

    def sync_sockets(self):
        # Saved with a Captures text of its own: a Capture Selection node, ANDed into the Selection.
        caps = self.get("captures")
        if caps is not None:
            del self["captures"]
            cams = next((s for s in self.inputs if s.identifier == "cameras"), None)
            sel = next((s for s in self.inputs if s.identifier == "selection"), None)
            if str(caps).strip() and cams is not None and cams.links and sel is not None:
                from .points import add_capture_selection

                prev = sel.links[0].from_socket if sel.links else None
                out = add_capture_selection(self.id_data, cams.links[0].from_socket, str(caps),
                                            location=(self.location.x, self.location.y - 420), selection=prev)
                for l in list(sel.links):
                    self.id_data.links.remove(l)
                self.id_data.links.new(out, sel)
        # Saved with Every N-th / Offset sockets and an Invert switch of its own: the same rule as nodes.
        old = {s.identifier: s for s in self.inputs if s.identifier in ("every", "offset")}
        if old:
            def stored(sock, default):
                v = getattr(sock, "default_value", None)  # its socket class is gone: read the stored property
                if v is None:
                    try:
                        v = sock["default_value"]
                    except (KeyError, TypeError):
                        v = default
                return int(v)

            every = stored(old["every"], 1) if "every" in old else 1
            offset = stored(old["offset"], 0) if "offset" in old else 0
            invert = bool(self.get("invert", False))
            for sock in old.values():
                self.inputs.remove(sock)
            if every > 1 or invert:
                from .points import add_every_nth

                cams = next((s for s in self.inputs if s.identifier == "cameras"), None)
                sel = next((s for s in self.inputs if s.identifier == "selection"), None)
                src = cams.links[0].from_socket if cams is not None and cams.links else None
                prev = sel.links[0].from_socket if sel is not None and sel.links else None
                if src is not None and sel is not None:
                    out = add_every_nth(self.id_data, src, max(every, 1), offset % max(every, 1), invert,
                                        location=(self.location.x, self.location.y - 260), selection=prev)
                    for l in list(sel.links):
                        self.id_data.links.remove(l)
                    self.id_data.links.new(out, sel)
            if "invert" in self:
                del self["invert"]
        super().sync_sockets()

    def compute(self, inputs, values):
        from ..core.sfm import select_frames

        cams, sel = inputs["cameras"], inputs.get("selection")
        try:
            with np.load(Path(cams.get("bake_dir") or "") / cams["file"]) as z:
                all_names = z["names"]
        except (OSError, KeyError) as e:
            raise NodeError(f"can't read the cameras: {e}") from e
        before = keep_mask(cams)
        idx = np.arange(len(all_names)) if before is None else np.flatnonzero(before)
        names = all_names[idx]
        a = None
        if sel:
            if sel.get("domain") not in (cams.get("hash"), *cams.get("aliases", [])):
                raise NodeError("Selection must be an Array on these Cameras (e.g. Pick Cameras of them)")
            try:
                vals = arrays.load(sel)
            except arrays.ArrayError as e:
                raise NodeError(str(e)) from e
            a = np.concatenate(vals) if vals else np.zeros(0, bool)
            if a.dtype != np.bool_:
                raise NodeError("Selection must be yes/no: turn the measure into one with Compare")
            if len(a) != len(names):
                raise NodeError(f"Selection has {len(a)} values for {len(names)} frames")
        mask = select_frames(names, a)
        keep = np.zeros(len(all_names), bool)
        keep[idx[mask]] = True
        out = with_keep(cams, keep)
        info = {"kept": f"{int(mask.sum()):,} of {len(names):,} frames"}
        groups = capture_groups(names)
        info["captures"] = ", ".join(f"{c} ({int(mask[s:e].sum())}/{e - s})" for c, s, e in groups[:6]) + \
            (f" … {len(groups) - 6} more" if len(groups) > 6 else "")
        return {"cameras": out}, info


class SPLATTING_OT_pick_cameras_add(bpy.types.Operator):
    """Add frames picked in the 3D view to this Pick Cameras node"""

    bl_idname = "splatting.pick_cameras_add"
    bl_label = "Add Picked Frames"
    bl_options = {"REGISTER", "UNDO"}

    tree: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    source: bpy.props.EnumProperty(
        items=[("FRUSTUMS", "Selected Frustums", "Frustums with a selected vertex in a Viewer's frustum mesh (Tab "
                                                  "into Edit Mode on it and select them)"),
               ("SHOWN", "Shown Frame", "The frame a Viewer's Look Through Camera shows")],
        options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        return {"FRUSTUMS": "Add the frustums selected in Edit Mode on a Viewer's frustum mesh of these Cameras",
                "SHOWN": "Add the frame a Viewer's Look Through Camera shows"}.get(props.source, cls.__doc__)

    def execute(self, context):
        from .. import scene3d

        tree = bpy.data.node_groups.get(self.tree)
        node = tree.nodes.get(self.node) if tree else None
        cams = (engine.result(node).inputs or {}).get("cameras") if node else None
        if not cams or not cams.get("ready"):
            self.report({"WARNING"}, "connect baked Cameras first")
            return {"CANCELLED"}
        new = scene3d.picked_frames(cams, self.source)
        if not new:
            self.report({"WARNING"}, "nothing picked: show these Cameras in a Viewer, then " +
                        ("select frustums in Edit Mode" if self.source == "FRUSTUMS" else "turn on Look Through Camera"))
            return {"CANCELLED"}
        try:
            old = parse_ranges(node.frames)
        except ValueError:
            old = []
        node.frames = format_ranges(old + new)
        self.report({"INFO"}, f"added {len(set(new) - set(old))} frames")
        return {"FINISHED"}


def selected_names(cams: dict, sel: dict) -> list[str]:
    """Names of the frames a Selection (bool Array on these Cameras) marks true."""
    if sel.get("domain") not in (cams.get("hash"), *cams.get("aliases", [])):
        raise NodeError("Selection must be an Array on these Cameras (e.g. Find Lost Cameras' Jump → Compare)")
    try:
        vals = arrays.load(sel)
    except arrays.ArrayError as e:
        raise NodeError(str(e)) from e
    if any(v.dtype != np.bool_ for v in vals):
        raise NodeError("Selection must be yes/no: turn the measure into one with Compare")
    names = load_cameras(cams)["names"]
    flat = np.concatenate(vals) if vals else np.zeros(0, bool)
    if len(flat) != len(names):
        raise NodeError(f"Selection has {len(flat)} values for {len(names)} frames")
    return [str(n) for n in names[flat]]


class SplattingRegisterImagesNode(SplattingNode, bpy.types.Node):
    """Drop the selected frames and register them again, plus every frame of the database no model has, one by
    one against the fixed model (COLMAP's mapper steps: PnP, triangulation, local bundle adjustment). The kept
    frames don't move, so the coordinates stay"""

    bl_idname = "SplattingRegisterImagesNode"
    bl_label = "Register Images"
    bl_icon = "CON_CAMERASOLVER"

    node_type = "register_images"
    node_version = 1
    inputs_def = (("database", "Database", "database", False), ("cameras", "Cameras", "cameras", False),
                  ("points", "Points", "points", False), ("selection", "Selection", "array", False))
    array_inputs = {"selection": "cameras"}
    input_tips = {"database": "Match's database (the one the mapper used)",
                  "cameras": "The model's Cameras (a mapper's, or an earlier Register Images')",
                  "points": "Optional: the model's Points; Filter Points of them = register against the kept "
                            "points only (the others are deleted from the model)",
                  "selection": "Optional: frames to drop and register again (bool Array on these Cameras), e.g. "
                               "Find Lost Cameras: Jump > 0.1 and Points Seen < 200; a Boolean true = all. Unlinked: "
                               "none (only frames no model has are registered)"}
    outputs_def = (("cameras", "Cameras", "cameras"), ("points", "Points", "points"))
    output_tips = {"cameras": "The model with the frames registered again (dropped ones that failed are left out)",
                   "points": "Its points, with the new frames' points triangulated"}
    required_inputs = ("cameras",)
    hashed_props = ("relaxed", "remove_only")

    relaxed: bpy.props.BoolProperty(
        name="Accept Harder Frames", default=False, update=on_change,
        description="Register frames with fewer pose inliers (15, ratio 0.15): more frames back, a few more wrong")
    remove_only: bpy.props.BoolProperty(
        name="Only Remove", default=False, update=on_change,
        description="Remove the selected frames from the model and register nothing (no Database needed): their "
                    "observations go, points left with fewer than 2 views go too")

    def hashed_settings(self, values):
        out = super().hashed_settings(values)
        if self.remove_only:
            out.pop("relaxed", None)
        else:
            out.pop("remove_only", None)  # older bakes stay valid
        return out

    def convert_inputs(self, inputs):
        cams, pts, db = inputs["cameras"], inputs.get("points"), inputs.get("database")
        if not self.remove_only and not db:
            raise NodeError("connect Database (or turn on Only Remove)")
        if self.remove_only and not inputs.get("selection"):
            raise NodeError("connect a Selection of the frames to remove")
        if self.remove_only:
            inputs = {k: v for k, v in inputs.items() if k != "database"}  # not needed: no rebake when it changes
        if cams.get("ready") and pts and pts.get("ready") and not CO.same_model(cams, pts):
            raise NodeError("the Points come from another model than the Cameras")
        if pts and pts.get("bake_dir") and cams.get("bake_dir") and pts.get("bake_dir") != cams.get("bake_dir"):
            raise NodeError("connect the Points of the same node as the Cameras (optionally through Filter Points)")
        if db and db.get("ready") and not db.get("matched"):
            raise NodeError("the database has no matches: connect Match's database")
        return inputs

    def job_plan(self, inputs, values):
        sel = inputs.get("selection")
        return {"drop": selected_names(inputs["cameras"], sel) if sel else []}

    def preview(self, inputs, values):
        n = len(self.job_plan(inputs, values)["drop"])
        total = int(inputs['cameras'].get('n', 0))
        if self.remove_only:
            return {"plan": f"remove {n} of {total} frames"}
        return {"plan": f"drop and register again {n} of {total} frames, plus frames no model has"}

    def draw_settings(self, context, layout):
        layout.prop(self, "remove_only")
        if not self.remove_only:
            layout.prop(self, "relaxed")


def _same_bake_points(inputs):
    cams, pts = inputs["cameras"], inputs.get("points")
    if cams.get("ready") and pts and pts.get("ready") and not CO.same_model(cams, pts):
        raise NodeError("the Points come from another model than the Cameras")
    if pts and pts.get("bake_dir") and cams.get("bake_dir") and pts.get("bake_dir") != cams.get("bake_dir"):
        raise NodeError("connect the Points of the same node as the Cameras (optionally through Filter Points)")


_POINTS_TIP = ("Optional: the model's Points through Filter Points: the removed points are deleted from the model "
               "first")


class SplattingTriangulateNode(SplattingNode, bpy.types.Node):
    """Triangulate the matches again with every pose fixed (COLMAP's point_triangulator): after Register Images,
    or to rebuild the points from scratch. The poses don't move, so the coordinates stay"""

    bl_idname = "SplattingTriangulateNode"
    bl_label = "Triangulate"
    bl_icon = "MESH_DATA"

    node_type = "triangulate"
    node_version = 1
    inputs_def = (("database", "Database", "database", False), ("cameras", "Cameras", "cameras", False),
                  ("points", "Points", "points", False))
    input_tips = {"database": "Match's database (the one the model was made from)",
                  "cameras": "The model's Cameras (a mapper's, Register Images', Bundle Adjust's)",
                  "points": _POINTS_TIP + " (with Clear Points off)"}
    outputs_def = (("cameras", "Cameras", "cameras"), ("points", "Points", "points"))
    output_tips = {"cameras": "The same frames and poses (intrinsics refined only with Refine Intrinsics)",
                   "points": "The new points"}
    required_inputs = ("database", "cameras")
    hashed_props = ("clear_points", "refine_intrinsics")

    clear_points: bpy.props.BoolProperty(
        name="Clear Points", default=True, update=on_change,
        description="Start from no points (COLMAP's default). Off: keep the existing points and extend their tracks")
    refine_intrinsics: bpy.props.BoolProperty(
        name="Refine Intrinsics", default=False, update=on_change,
        description="Let the final bundle adjustment of the points also refine focal length and distortion")

    def convert_inputs(self, inputs):
        _same_bake_points(inputs)
        db = inputs["database"]
        if db.get("ready") and not db.get("matched"):
            raise NodeError("the database has no matches: connect Match's database")
        if self.clear_points and inputs.get("points"):
            inputs = {k: v for k, v in inputs.items() if k != "points"}  # cleared anyway
        return inputs

    def draw_settings(self, context, layout):
        layout.prop(self, "clear_points")
        layout.prop(self, "refine_intrinsics")


class SplattingBundleAdjustNode(SplattingNode, bpy.types.Node):
    """Refine poses, intrinsics and points of the whole model together (COLMAP's bundle adjustment, CPU). The
    gauge is fixed, so Align and Scale downstream still fit"""

    bl_idname = "SplattingBundleAdjustNode"
    bl_label = "Bundle Adjust"
    bl_icon = "MOD_MESHDEFORM"

    node_type = "bundle_adjust"
    node_version = 1
    inputs_def = (("cameras", "Cameras", "cameras", False), ("points", "Points", "points", False))
    input_tips = {"cameras": "The model's Cameras", "points": _POINTS_TIP}
    outputs_def = (("cameras", "Cameras", "cameras"), ("points", "Points", "points"))
    output_tips = {"cameras": "The refined Cameras", "points": "The refined Points"}
    params_def = (("max_iterations", "Max Iterations", "int",
                   dict(default=100, min=1, soft_max=500,
                        description="Ceres iterations at most (COLMAP's default 100); it usually converges earlier")),)
    required_inputs = ("cameras",)
    hashed_props = ("refine_poses", "refine_focal", "refine_principal_point", "refine_distortion", "loss")
    perf_props = (("threads", "threads"),)

    refine_poses: bpy.props.BoolProperty(name="Refine Poses", default=True, update=on_change,
                                         description="Move the frames (off: only points and intrinsics change)")
    refine_focal: bpy.props.BoolProperty(name="Refine Focal Length", default=True, update=on_change,
                                         description="Refine each camera's focal length")
    refine_principal_point: bpy.props.BoolProperty(
        name="Refine Principal Point", default=False, update=on_change,
        description="Refine the principal point too (COLMAP leaves it fixed: it is poorly constrained)")
    refine_distortion: bpy.props.BoolProperty(name="Refine Distortion", default=True, update=on_change,
                                              description="Refine the lens distortion parameters")
    loss: bpy.props.EnumProperty(
        name="Loss", default="TRIVIAL", update=on_change,
        description="How large reprojection errors count",
        items=[("TRIVIAL", "Squared", "Plain least squares (COLMAP's default)"),
               ("SOFT_L1", "Soft L1", "Large errors count less: robust to some wrong matches"),
               ("CAUCHY", "Cauchy", "Large errors count much less: most robust, can ignore real errors")])
    threads: bpy.props.IntProperty(name="Threads", default=0, min=0, max=256,
                                   description="0 = the preferences' default (automatic). Never changes the result")

    def convert_inputs(self, inputs):
        _same_bake_points(inputs)
        return inputs

    def draw_settings(self, context, layout):
        col = layout.column(align=True)
        for p in ("refine_poses", "refine_focal", "refine_principal_point", "refine_distortion"):
            col.prop(self, p)
        layout.prop(self, "loss")


ARUCO_DICTS = ["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250",
               "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_7X7_50", "DICT_7X7_250",
               "DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_36h11"]


class SplattingDetectMarkersNode(SplattingNode, bpy.types.Node):
    """ArUco markers in every registered frame, each corner triangulated from all frames that see it (COLMAP's
    RANSAC triangulation): Markers for Align (a tag as the origin) and Scale (the printed size)"""

    bl_idname = "SplattingDetectMarkersNode"
    bl_label = "Detect Markers"
    bl_icon = "TRACKER"

    node_type = "detect_markers"
    node_version = 1
    inputs_def = (("cameras", "Cameras", "cameras", False),)
    input_tips = {"cameras": "The model's Cameras (frames are read from the Features image folder)"}
    outputs_def = (("markers", "Markers", "markers"),)
    output_tips = {"markers": "Triangulated marker corners (model coordinates) and every detection"}
    required_inputs = ("cameras",)
    hashed_props = ("dictionary",)
    perf_props = (("threads", "threads"),)

    dictionary: bpy.props.EnumProperty(
        name="Dictionary", default="DICT_6X6_250", update=on_change,
        description="The ArUco family the printed markers come from",
        items=[(d, d.replace("DICT_", "").replace("_", " "), "") for d in ARUCO_DICTS])
    threads: bpy.props.IntProperty(name="Threads", default=0, min=0, max=256,
                                   description="0 = the preferences' default (automatic). Never changes the result")

    def draw_settings(self, context, layout):
        layout.prop(self, "dictionary", text="")


def load_markers(h: dict) -> dict:
    try:
        with np.load(Path(h.get("bake_dir") or "") / h["file"]) as z:
            return {k: z[k] for k in ("ids", "corners", "views")}
    except (OSError, KeyError) as e:
        raise NodeError(f"can't read the markers: {e}") from e


def chosen_markers(h: dict, text: str) -> tuple[np.ndarray, np.ndarray]:
    """(ids, corners in the files' coordinates) of the markers listed in `text` (empty: all)."""
    z = load_markers(h)
    ids, corners = z["ids"], z["corners"]
    want = parse_ids(text)
    if want:
        missing = sorted(set(want) - set(int(i) for i in ids))
        if missing:
            raise NodeError(f"marker {', '.join(f'#{m}' for m in missing)} not triangulated (have "
                            f"{', '.join(f'#{int(i)}' for i in ids) or 'none'})")
        pick = np.isin(ids, want)
        ids, corners = ids[pick], corners[pick]
    if not len(ids):
        raise NodeError("no triangulated markers")
    return ids, corners


# 3D link types Align and Scale carry through (each one an optional input → output pair). Any handle with
# `coords` (core/coords.py) works: adding a type here is all it takes.
GEOMETRY = (("cameras", "Cameras"), ("points", "Points"), ("markers", "Markers"))


def _apply(inputs: dict, m: np.ndarray, aligned: bool) -> dict:
    return {t: CO.with_coords(inputs[t], m, aligned) for t, _label in GEOMETRY if inputs.get(t)}


class _CoordsNode(SplattingNode):
    kind = "LIGHT"
    inputs_def = tuple((t, label, t, False) for t, label in GEOMETRY)
    outputs_def = tuple((t, label, t) for t, label in GEOMETRY)

    def reference(self, inputs) -> dict:
        """The first linked 3D input (all share one model, so one coordinate frame)."""
        given = [inputs[t] for t, _label in GEOMETRY if inputs.get(t)]
        if not given:
            raise NodeError("connect " + ", ".join(label for _t, label in GEOMETRY[:-1]) + f" or {GEOMETRY[-1][1]}")
        if not CO.same_model(*given):
            raise NodeError("the inputs must come from the same model")
        for t, label in GEOMETRY:
            if self.outputs[t].is_linked and not inputs.get(t):
                raise NodeError(f"connect {label} to get them out")
        return given[0]

    def up_hint(self, inputs, ref: dict) -> np.ndarray:
        """Model-coordinate "up" for markers facing sideways: the phones' average up with Cameras, else the
        Viewer's display up."""
        cams = inputs.get("cameras")
        if cams:
            with np.load(Path(cams.get("bake_dir") or "") / cams["file"]) as cz:
                return -cz["R"][:, :, 1].mean(0)
        d = CO.display(ref)
        return np.linalg.solve(d[:3, :3], [0.0, 0.0, 1.0])


class SplattingAlignNode(_CoordsNode, bpy.types.Node):
    """Set the model's origin and axes (blue z = up): from an Empty placed in the 3D view, or from ArUco
    markers. Carries any of Cameras, Points and Markers through; changes only the coordinates the links carry:
    instant, nothing rewritten"""

    bl_idname = "SplattingAlignNode"
    bl_label = "Align"
    bl_icon = "ORIENTATION_GIMBAL"

    node_type = "align"
    node_version = 1
    input_tips = {"cameras": "Optional: the model's Cameras", "points": "Optional: its Points",
                  "markers": "Optional: its Markers (Detect Markers); Markers mode aligns on them"}
    output_tips = {t: f"The {label} in the new coordinates" for t, label in GEOMETRY}
    hashed_props = ("mode", "marker_ids")

    mode: bpy.props.EnumProperty(
        name="Mode", default="EMPTY", update=on_change,
        items=[("EMPTY", "Empty", "The Empty's position and axes become the origin and axes (z = up). Place it on "
                                  "the floor with the button, then move and turn it with Blender's gizmo"),
               ("MARKERS", "Markers", "One marker: its centre and axes (x along its top edge, z out of its face). "
                                      "Several: the plane through them, z towards their faces")])
    target: bpy.props.PointerProperty(type=bpy.types.Object, name="Empty", update=on_change,
                                      description="The Empty that marks the new origin and axes")
    marker_ids: bpy.props.StringProperty(
        name="Markers", default="", update=on_change,
        description="Marker ids to use (picked in the dropdown; comma-separated); empty = all triangulated")

    def choice_items(self, prop):
        h = (engine.result(self).inputs or {}).get("markers")
        if not h:
            raise NodeError("link Detect Markers' Markers to list them")
        z = load_markers(h)
        return [(str(int(i)), f"#{int(i)} ({int(np.min(v)):,} views)") for i, v in zip(z["ids"], z["views"])]

    def hashed_settings(self, values):
        out = super().hashed_settings(values)
        if self.mode == "EMPTY":
            out["empty"] = (np.round(np.asarray(empty_rigid(self.target)), 6).tolist() if self.target else None)
            out.pop("marker_ids", None)
        return out

    def compute(self, inputs, values):
        ref = self.reference(inputs)
        m = CO.matrix(ref)
        if self.mode == "EMPTY":
            if self.target is None:
                raise NodeError("pick an Empty, or press Place Empty")
            new = np.linalg.inv(empty_rigid(self.target)) @ CO.display(ref)
            info = {"origin": f"at {self.target.name}"}
        else:
            if not inputs.get("markers"):
                raise NodeError("connect Detect Markers' Markers")
            ids, corners = chosen_markers(inputs["markers"], self.marker_ids)
            origin, R, off = tag_frame(list(corners), up_hint=self.up_hint(inputs, ref))
            s = CO.scale_of(m)
            new = np.diag([s, s, s, 1.0]) @ np.linalg.inv(CO.rigid(origin, R))
            info = {"origin": f"marker{'s' if len(ids) > 1 else ''} {', '.join(f'#{int(i)}' for i in ids)}"
                              + (f" · corners up to {off * s:.3g} off their plane" if len(ids) > 1 else "")}
        return _apply(inputs, new, True), info

    def draw_settings(self, context, layout):
        layout.prop(self, "mode", expand=True)
        if self.mode == "EMPTY":
            row = layout.row(align=True)
            row.prop(self, "target", text="")
            op = row.operator("splatting.place_empty", text="", icon="EMPTY_AXIS")
            op.tree, op.node = self.id_data.name, self.name
        else:
            from .choices import draw_choices

            draw_choices(layout, self, "marker_ids", "markers")


class SplattingScaleNode(_CoordsNode, bpy.types.Node):
    """Scale the model to metres: from ArUco markers of a known printed size, or by a factor. Carries any of
    Cameras, Points and Markers through; changes only the coordinates the links carry"""

    bl_idname = "SplattingScaleNode"
    bl_label = "Scale"
    bl_icon = "FULLSCREEN_ENTER"

    node_type = "scale"
    node_version = 1
    input_tips = {"cameras": "Optional: the model's Cameras", "points": "Optional: its Points",
                  "markers": "Optional: its Markers (Detect Markers); Markers mode measures them"}
    output_tips = {t: f"The {label}, scaled about the origin" for t, label in GEOMETRY}
    params_def = (("marker_size", "Marker Size", "float",
                   dict(default=0.07, min=1e-4, soft_max=1.0, precision=4, step=0.1, subtype="DISTANCE",
                        unit="LENGTH",
                        description="Printed side of the markers (the outer black square), in scene units: type "
                                    "\"70 mm\" or \"7 cm\". The model is scaled so the markers measure this")),
                  ("factor", "Factor", "float",
                   dict(default=1.0, min=1e-6, soft_max=100.0, precision=4,
                        description="Factor mode: multiply all sizes by this")))
    hashed_props = ("mode", "marker_ids")

    mode: bpy.props.EnumProperty(
        name="Mode", default="MARKERS", update=on_change,
        items=[("MARKERS", "Markers", "The average measured marker side becomes the printed size: metres"),
               ("FACTOR", "Factor", "Multiply all sizes by a number")])
    marker_ids: bpy.props.StringProperty(
        name="Markers", default="", update=on_change,
        description="Marker ids to measure (picked in the dropdown; comma-separated); empty = all triangulated")

    def choice_items(self, prop):
        h = (engine.result(self).inputs or {}).get("markers")
        if not h:
            raise NodeError("link Detect Markers' Markers to list them")
        z = load_markers(h)
        return [(str(int(i)), f"#{int(i)} ({int(np.min(v)):,} views)") for i, v in zip(z["ids"], z["views"])]

    def hashed_settings(self, values):
        out = super().hashed_settings(values)
        if self.mode == "MARKERS":
            out.pop("factor", None)
        else:
            out.pop("marker_size", None)
            out.pop("marker_ids", None)
        return out

    def sync_sockets(self):
        old = next((s for s in self.inputs if s.identifier == "size_mm"), None)
        if old is not None:  # saved with Marker Size in millimetres: now a scene length
            mm = getattr(old, "default_value", None)  # its socket class is gone: read the stored property
            if mm is None:
                try:
                    mm = old["default_value"]
                except (KeyError, TypeError):
                    mm = 70.0
            mm, froms = float(mm), [l.from_socket for l in old.links]
            self.inputs.remove(old)
            self.add_missing_inputs()
            new = self.inputs["marker_size"] if "marker_size" in self.inputs else None
            if new is not None:
                new.default_value = mm / 1000.0
                for f in froms:
                    self.id_data.links.new(f, new)
        super().sync_sockets()
        for s in self.inputs:
            if s.identifier == "marker_size":
                s.enabled = self.mode == "MARKERS"
            elif s.identifier == "factor":
                s.enabled = self.mode == "FACTOR"

    def compute(self, inputs, values):
        ref = self.reference(inputs)
        m = CO.matrix(ref)
        if self.mode == "FACTOR":
            f = float(values["factor"])
            info = {"scale": f"× {f:.4g}"}
        else:
            if not inputs.get("markers"):
                raise NodeError("connect Detect Markers' Markers")
            ids, corners = chosen_markers(inputs["markers"], self.marker_ids)
            sides = marker_sides(corners) * CO.scale_of(m)  # in the input's units
            f = float(values["marker_size"]) / float(sides.mean())
            out = sides * f  # in scene units
            info = {"scale": f"× {f:.4g}: 1 model unit = {_length(CO.scale_of(m) * f)}",
                    "sides": f"{_length(out.min())}–{_length(out.max())} (spread {_length(out.std())}) over "
                             f"{len(ids)} marker{'s' if len(ids) > 1 else ''}"}
        new = np.diag([f, f, f, 1.0]) @ m
        return _apply(inputs, new, bool((ref.get("coords") or {}).get("aligned"))), info

    def draw_settings(self, context, layout):
        layout.prop(self, "mode", expand=True)
        if self.mode == "MARKERS":
            from .choices import draw_choices

            draw_choices(layout, self, "marker_ids", "markers")


def _length(v: float) -> str:
    """A length in the scene's units ("70.1 mm"), or a plain number with no unit system."""
    us = bpy.context.scene.unit_settings if bpy.context.scene else None
    if us is None or us.system == "NONE":
        return f"{v:.4g}"
    return bpy.utils.units.to_string(us.system, "LENGTH", v * us.scale_length, precision=3)


def empty_rigid(obj) -> np.ndarray:
    """The object's world placement without scale (location + rotation)."""
    m = obj.matrix_world
    out = np.eye(4)
    out[:3, :3] = np.array(m.to_quaternion().to_matrix())
    out[:3, 3] = np.array(m.translation)
    return out


class SPLATTING_OT_place_empty(bpy.types.Operator):
    """Put an Empty at the automatic upright guess (floor height, phones held upright) and use it for this Align
    node; then move and turn it with Blender's gizmo"""

    bl_idname = "splatting.place_empty"
    bl_label = "Place Empty"
    bl_options = {"REGISTER", "UNDO"}

    tree: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree)
        node = tree.nodes.get(self.node) if tree else None
        if node is None:
            return {"CANCELLED"}
        r = engine.result(node)
        cams = (r.inputs or {}).get("cameras")
        if not cams or not cams.get("ready"):
            self.report({"WARNING"}, "connect baked Cameras first")
            return {"CANCELLED"}
        root = Path(cams.get("bake_dir") or "")
        with np.load(root / cams["file"]) as z:
            R, C = z["R"], z["C"]
        pts = (r.inputs or {}).get("points")
        xyz = C
        if pts and pts.get("ready"):
            with np.load(Path(pts.get("bake_dir") or "") / pts["file"]) as z:
                xyz = z["xyz"].astype(np.float64)
        origin, axes = auto_upright(R, xyz)
        placed = CO.display(cams) @ CO.rigid(origin, axes)
        placed[:3, :3] /= CO.scale_of(placed)
        obj = node.target
        if obj is None:
            obj = bpy.data.objects.new(f"{node.name} Origin", None)
            obj.empty_display_type = "ARROWS"
            context.scene.collection.objects.link(obj)
        from mathutils import Matrix

        obj.empty_display_size = 0.1 * scene_size(C) * CO.scale_of(CO.display(cams))
        obj.matrix_world = Matrix(placed.tolist())
        node.target = obj
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        engine.touch()
        return {"FINISHED"}


_watched: dict = {}


@bpy.app.handlers.persistent
def on_depsgraph_update(scene, depsgraph):
    """An Empty used by a node (Align, Environment from Splats) moved: re-evaluate (object pointers give no update
    callback)."""
    targets = {n.target.name for t in engine.splatting_trees() for n in t.nodes
               if isinstance(getattr(n, "target", None), bpy.types.Object)}
    if not targets:
        return
    for u in depsgraph.updates:
        if u.is_updated_transform and isinstance(u.id, bpy.types.Object) and u.id.original.name in targets:
            engine.touch()
            return


CLASSES = [SplattingFindLostCamerasNode, SplattingPickCamerasNode, SplattingSelectCamerasNode, SPLATTING_OT_pick_cameras_add,
           SplattingRegisterImagesNode, SplattingTriangulateNode, SplattingBundleAdjustNode, SplattingDetectMarkersNode, SplattingAlignNode,
           SplattingScaleNode, SPLATTING_OT_place_empty]
