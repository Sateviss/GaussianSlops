"""Sidebar panels (Bakes, orphaned bakes, setup), status bar line, Add menu."""

from __future__ import annotations

import bpy

from . import engine
from . import prefs as P
from .core.bakes import human_size
from .nodes.base import fmt_seconds, hardware_line, hardware_warning
from .operators import ORPHANS

SPARK = "▁▂▃▄▅▆▇█"


def sparkline(values, lo=0.0, hi=100.0, width=40) -> str:
    vals = [v for v in values if v is not None][-width:]
    if not vals:
        return ""
    span = (hi - lo) or 1.0
    return "".join(SPARK[min(len(SPARK) - 1, max(0, int((v - lo) / span * (len(SPARK) - 1) + 0.5)))] for v in vals)


class _SplattingPanel:
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Splatting"

    @classmethod
    def poll(cls, context):
        s = context.space_data
        return s is not None and getattr(s, "tree_type", "") == engine.TREE_IDNAME


class SPLATTING_PT_bakes(_SplattingPanel, bpy.types.Panel):
    bl_label = "Bakes"

    def draw(self, context):
        layout = self.layout
        layout.label(text=str(P.scene_dir()), icon="FILE_FOLDER")
        if not bpy.data.filepath:
            layout.label(text="Save the .blend in the scene folder", icon="ERROR")
        jobs = engine.JOBS.jobs
        if not jobs:
            layout.label(text="No bakes this session")
        for j in reversed(jobs[-20:]):
            box = layout.box()
            row = box.row()
            icon = dict(queued="SORTTIME", running="PLAY", done="CHECKMARK", failed="ERROR", cancelled="CANCEL")
            row.label(text=j.label, icon=icon.get(j.state, "DOT"))
            if j.active:
                op = row.operator("splatting.cancel", text="", icon="X")
                op.tree, op.node = j.key
            if j.state == "running":
                prog = j.progress or {}
                f = float(prog.get("fraction", 0.0))
                eta = prog.get("eta")
                box.progress(factor=f, type="BAR",
                             text=f"{prog.get('message') or 'running'} · {f * 100:.0f}%" + (f" · {fmt_seconds(eta)} left" if eta else ""))
                hw = hardware_line(prog)
                if hw:
                    box.label(text=hw, icon="MEMORY")
                spark = sparkline([s[1] for s in j.samples])
                if spark:
                    box.label(text=f"GPU {spark}")
                warn = hardware_warning(prog)
                if warn:
                    box.label(text=warn, icon="ERROR")
            elif j.state == "done":
                box.label(text=f"done in {fmt_seconds(j.finished - j.started)}")
            elif j.error:
                box.label(text=j.error[:100])
        row = layout.row(align=True)
        row.operator("splatting.cancel_all", icon="X")
        row.operator("splatting.clear_finished", icon="BRUSH_DATA")
        layout.operator("splatting.refresh", icon="FILE_REFRESH")


class SPLATTING_PT_orphans(_SplattingPanel, bpy.types.Panel):
    bl_label = "Orphaned Bakes"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.operator("splatting.scan_orphans", icon="VIEWZOOM")
        if not ORPHANS["scanned"]:
            return
        items = ORPHANS["items"]
        if not items:
            layout.label(text="None: every bake folder is in use")
            return
        layout.label(text=f"{len(items)} folders, {human_size(sum(o['size'] for o in items))}")
        col = layout.column(align=True)
        for o in items[:50]:
            row = col.row(align=True)
            row.label(text=f"{o['node_type']}/{o['name']}  {human_size(o['size'])}")
            op = row.operator("splatting.delete_orphans", text="", icon="TRASH")
            op.path = o["path"]
        op = layout.operator("splatting.delete_orphans", text="Delete all listed", icon="TRASH")
        op.path = ""


class SPLATTING_PT_setup(_SplattingPanel, bpy.types.Panel):
    bl_label = "Setup"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        for name in ("python", "colmap", "ffmpeg", "ffprobe"):
            path = P.tool(name)
            layout.label(text=f"{name}: {path or 'not found'}", icon="CHECKMARK" if path else "ERROR")
        layout.operator("splatting.check_setup", icon="CHECKMARK")
        P.draw_check_result(layout)


def draw_statusbar(self, context):
    running = [j for j in engine.JOBS.jobs if j.state == "running"]
    queued = sum(1 for j in engine.JOBS.jobs if j.state == "queued")
    if not running and not queued:
        return
    row = self.layout.row(align=True)
    parts = [f"Splatting: {len(running)} running" + (f", {queued} queued" if queued else "")]
    gpu_job = next((j for j in running if j.gpu), running[0] if running else None)
    if gpu_job and gpu_job.progress:
        parts.append(f"{float(gpu_job.progress.get('fraction', 0)) * 100:.0f}%")
        hw = hardware_line(gpu_job.progress)
        if hw:
            parts.append(hw)
    row.label(text=" · ".join(parts), icon="RENDER_STILL")


# ---- Add menu ----------------------------------------------------------------------------------

MENU = [
    ("Input & Frames", "SplattingInputMenu", ["SplattingMediaNode", "SplattingFrameScoresNode",
                                               "SplattingPickFramesNode", "SplattingFilterFramesNode",
                                               "SplattingTransformFramesNode", "SplattingResizeFramesNode"]),
    ("Sparse Reconstruction", "SplattingSparseMenu", ["SplattingDetectExifNode", "SplattingAttachIntrinsicsNode", "SplattingFeaturesNode",
                                                      "SplattingMatchNode", "SplattingGlobalMapperNode",
                                                      "SplattingIncrementalMapperNode"]),
    ("Model Editing", "SplattingCamerasMenu", ["SplattingFindLostCamerasNode", "SplattingPickCamerasNode", "SplattingSelectCamerasNode", "SplattingRegisterImagesNode",
                                                "SplattingTriangulateNode", "SplattingBundleAdjustNode",
                                                "SplattingDetectMarkersNode", "SplattingAlignNode", "SplattingScaleNode"]),
    ("Points", "SplattingPointsMenu", ["SplattingPointAttributesNode", "SplattingDistanceToCamerasNode",
                                       "SplattingFilterPointsNode", "SplattingSetPointColourNode"]),
    ("Dense", "SplattingDenseMenu", ["SplattingUndistortNode", "SplattingPatchMatchNode", "SplattingRenderPointsNode",
                                     "SplattingMonocularDepthNode", "SplattingFillDepthNode", "SplattingPromptDepthNode",
                                     "SplattingFuseDepthNode", "SplattingMultiviewVotesNode"]),
    ("Volume", "SplattingVolumeMenu", ["SplattingVolumeToPointsNode", "SplattingVolumeAttributesNode",
                                          "SplattingFilterVolumeNode", "SplattingSampleVolumeNode",
                                          "SplattingVolumeBooleanNode"]),
    ("Splats", "SplattingSplatsMenu", ["SplattingTrainSplatsNode", "SplattingSplatAttributesNode", "SplattingNeighbourDistanceNode",
                                       "SplattingFilterSplatsNode", "SplattingEnvironmentFromSplatsNode"]),
    ("Input Values", "SplattingValuesMenu", ["SplattingValueNode", "SplattingIntegerNode", "SplattingBooleanNode"]),
    ("Math", "SplattingMathMenu", ["SplattingMathNode", "SplattingClampNode", "SplattingMapRangeNode",
                                   "SplattingCompareNode", "SplattingBooleanMathNode", "SplattingSwitchNode",
                                   "SplattingFloatToIntNode", "SplattingRollingNode",
                                   "SplattingArrayStatisticNode", "SplattingFloatCurveNode"]),
    ("Vector", "SplattingVectorMenu", ["SplattingCombineXYZNode", "SplattingSeparateXYZNode",
                                       "SplattingVectorMathNode"]),
    ("Utility", "SplattingUtilityMenu", ["SplattingIndexNode", "SplattingCaptureSelectionNode", "SplattingRandomValueNode",
                                         "SplattingJoinNode", "SplattingGeometryNodesNode", "SplattingViewerNode"]),
    # Blender's own layout nodes: the evaluation follows reroutes and ignores frames.
    ("Layout", "SplattingLayoutMenu", ["NodeFrame", "NodeReroute"]),
]


def _menu_class(label, idname, node_ids):
    def draw(self, context):
        for nid in node_ids:
            # Add-on node classes aren't attributes of bpy.types in Blender 5.3; ask RNA for them.
            cls = bpy.types.Node.bl_rna_get_subclass_py(nid) or getattr(bpy.types, nid, None)
            text = (getattr(cls, "bl_label", "") or cls.bl_rna.name) if cls else nid  # built-ins: RNA name
            op = self.layout.operator("node.add_node", text=text)
            op.type = nid
            op.use_transform = True

    return type(f"NODE_MT_{idname}", (bpy.types.Menu,), dict(bl_idname=f"NODE_MT_{idname}", bl_label=label, draw=draw))


MENU_CLASSES = [_menu_class(*m) for m in MENU]
FIRST_GENERIC = "Input Values"


def draw_add_menu(self, context):
    s = context.space_data
    if getattr(s, "tree_type", "") != engine.TREE_IDNAME:
        return
    layout = self.layout
    for cls in MENU_CLASSES:
        if cls.bl_label == FIRST_GENERIC:  # below: values, math and utilities that work on any type above
            layout.separator()
        layout.menu(cls.bl_idname)
    layout.menu("NODE_MT_SplattingGroupMenu")
    layout.separator()
    layout.operator("splatting.new_tree", icon="ADD")


CLASSES = [SPLATTING_PT_bakes, SPLATTING_PT_orphans, SPLATTING_PT_setup, *MENU_CLASSES]
