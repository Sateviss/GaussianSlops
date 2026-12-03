"""Model editing (BLENDER_PLAN.md §7): Find Lost Cameras, Register Images, Detect Markers, Align, Scale.

Ref: notebooks/01_video_to_sparse.py §6c (lost cameras), §7 (orientation), §8 (scale from ArUco markers).
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from ..core import arrays
from ..core import coords as CO
from ..core.sfm import (auto_upright, camera_jumps, capture_groups, marker_sides, parse_ids, scene_size,
                        tag_frame)
from .. import engine
from ..engine import NodeError
from .base import SplattingNode, on_change
from .points import keep_mask, points_file


def load_cameras(h: dict) -> dict:
    try:
        with np.load(Path(h.get("bake_dir") or "") / h["file"]) as z:
            return {k: z[k] for k in ("names", "C")}
    except (OSError, KeyError) as e:
        raise NodeError(f"can't read the cameras: {e}") from e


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
    input_tips = {"database": "Match's database (the one the mapper used)",
                  "cameras": "The model's Cameras (a mapper's, or an earlier Register Images')",
                  "points": "Optional: the model's Points; Filter Points of them = register against the kept "
                            "points only (the others are deleted from the model)",
                  "selection": "Optional: frames to drop and register again (bool Array on these Cameras), e.g. "
                               "Find Lost Cameras: Jump > 0.1 and Points Seen < 200. Without it, only frames no "
                               "model has are registered"}
    outputs_def = (("cameras", "Cameras", "cameras"), ("points", "Points", "points"))
    output_tips = {"cameras": "The model with the frames registered again (dropped ones that failed are left out)",
                   "points": "Its points, with the new frames' points triangulated"}
    required_inputs = ("database", "cameras")
    hashed_props = ("relaxed",)

    relaxed: bpy.props.BoolProperty(
        name="Accept Harder Frames", default=False, update=on_change,
        description="Register frames with fewer pose inliers (15, ratio 0.15): more frames back, a few more wrong")

    def convert_inputs(self, inputs):
        cams, pts, db = inputs["cameras"], inputs.get("points"), inputs["database"]
        if cams.get("ready") and pts and pts.get("ready") and not CO.same_model(cams, pts):
            raise NodeError("the Points come from another model than the Cameras")
        if pts and pts.get("bake_dir") and cams.get("bake_dir") and pts.get("bake_dir") != cams.get("bake_dir"):
            raise NodeError("connect the Points of the same node as the Cameras (optionally through Filter Points)")
        if db.get("ready") and not db.get("matched"):
            raise NodeError("the database has no matches: connect Match's database")
        return inputs

    def job_plan(self, inputs, values):
        sel = inputs.get("selection")
        return {"drop": selected_names(inputs["cameras"], sel) if sel else []}

    def preview(self, inputs, values):
        n = len(self.job_plan(inputs, values)["drop"])
        return {"plan": f"drop and register again {n} of {int(inputs['cameras'].get('n', 0))} frames"
                        + ", plus frames no model has"}

    def draw_settings(self, context, layout):
        layout.prop(self, "relaxed")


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
    marker_ids: bpy.props.StringProperty(name="Markers", default="", update=on_change,
                                         description="Marker ids to use, e.g. \"3, 7\" (empty: all triangulated)")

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
            layout.prop(self, "marker_ids")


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
    params_def = (("size_mm", "Marker Size", "float",
                   dict(default=70.0, min=1.0, soft_max=1000.0, precision=1,
                        description="Printed side of the markers in millimetres (the outer black square)")),
                  ("factor", "Factor", "float",
                   dict(default=1.0, min=1e-6, soft_max=100.0, precision=4,
                        description="Factor mode: multiply all sizes by this")))
    hashed_props = ("mode", "marker_ids")

    mode: bpy.props.EnumProperty(
        name="Mode", default="MARKERS", update=on_change,
        items=[("MARKERS", "Markers", "The average measured marker side becomes the printed size: metres"),
               ("FACTOR", "Factor", "Multiply all sizes by a number")])
    marker_ids: bpy.props.StringProperty(name="Markers", default="", update=on_change,
                                         description="Marker ids to measure, e.g. \"3, 7\" (empty: all triangulated)")

    def hashed_settings(self, values):
        out = super().hashed_settings(values)
        if self.mode == "MARKERS":
            out.pop("factor", None)
        else:
            out.pop("size_mm", None)
            out.pop("marker_ids", None)
        return out

    def sync_sockets(self):
        super().sync_sockets()
        for s in self.inputs:
            if s.identifier == "size_mm":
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
            f = float(values["size_mm"]) / 1000.0 / float(sides.mean())
            mm = sides * f * 1000
            info = {"scale": f"× {f:.4g}: 1 unit = {CO.scale_of(m) * f:.4g} m",
                    "sides": f"{mm.min():.1f}–{mm.max():.1f} mm (spread {mm.std():.1f}) over "
                             f"{len(ids)} marker{'s' if len(ids) > 1 else ''}"}
        new = np.diag([f, f, f, 1.0]) @ m
        return _apply(inputs, new, bool((ref.get("coords") or {}).get("aligned"))), info

    def draw_settings(self, context, layout):
        layout.prop(self, "mode", expand=True)
        if self.mode == "MARKERS":
            layout.prop(self, "marker_ids")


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
    """An Empty used by an Align node moved: re-evaluate (object pointers give no update callback)."""
    targets = {n.target.name for t in engine.splatting_trees() for n in t.nodes
               if getattr(n, "bl_idname", "") == "SplattingAlignNode" and n.target}
    if not targets:
        return
    for u in depsgraph.updates:
        if u.is_updated_transform and isinstance(u.id, bpy.types.Object) and u.id.original.name in targets:
            engine.touch()
            return


CLASSES = [SplattingFindLostCamerasNode, SplattingRegisterImagesNode, SplattingDetectMarkersNode, SplattingAlignNode,
           SplattingScaleNode, SPLATTING_OT_place_empty]
