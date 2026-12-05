"""Operators: Bake / Free / Cancel, orphaned bakes, folders, viewer, a starter tree."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import bpy

from . import engine
from . import prefs as P
from .core.bakes import BakeStore, human_size


class _NodeOp:
    tree: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def get(self, context):
        tree = bpy.data.node_groups.get(self.tree) if self.tree else getattr(context.space_data, "edit_tree", None)
        if tree is None:
            return None, None
        if self.node and engine.SEP in self.node:  # a job's key (Bakes panel): a node inside a group
            node = engine.resolve_key(tree.name, self.node)
            if node is not None:
                engine.show_instance(node.id_data.name, tree.name, tuple(self.node.split(engine.SEP)[:-1]))
            return (node.id_data if node is not None else None), node
        node = tree.nodes.get(self.node) if self.node else tree.nodes.active
        return tree, node


class SPLATTING_OT_bake(_NodeOp, bpy.types.Operator):
    """Bake this node, baking missing or stale nodes upstream first"""

    bl_idname = "splatting.bake"
    bl_label = "Bake"

    def execute(self, context):
        tree, node = self.get(context)
        if node is None or not engine.is_ours(node):
            return {"CANCELLED"}
        try:
            queued = engine.bake(tree, node.name)
        except engine.NodeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if not queued:
            self.report({"INFO"}, "Nothing to bake")
        ensure_timer()
        return {"FINISHED"}


class SPLATTING_OT_free(_NodeOp, bpy.types.Operator):
    """Delete this node's bake folder (its current settings' result)"""

    bl_idname = "splatting.free"
    bl_label = "Free Bake"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event, title="Delete this bake from disk?",
                                                     confirm_text="Delete")

    def execute(self, context):
        tree, node = self.get(context)
        if node is None:
            return {"CANCELLED"}
        try:
            engine.free(tree, node.name)
        except OSError as e:
            self.report({"ERROR"}, f"Can't delete {node.name}'s bake: {e}")
            return {"CANCELLED"}
        return {"FINISHED"}


class SPLATTING_OT_cancel(_NodeOp, bpy.types.Operator):
    """Stop this node's bake (kills the worker; resumable steps keep their partial results)"""

    bl_idname = "splatting.cancel"
    bl_label = "Cancel Bake"

    def execute(self, context):
        tree, node = self.get(context)
        if node is not None:
            engine.cancel(tree, node.name)
        return {"FINISHED"}


class SPLATTING_OT_cancel_all(bpy.types.Operator):
    """Stop every queued and running bake"""

    bl_idname = "splatting.cancel_all"
    bl_label = "Cancel All Bakes"

    def execute(self, context):
        engine.JOBS.cancel_all()
        engine.touch()
        return {"FINISHED"}


class SPLATTING_OT_clear_finished(bpy.types.Operator):
    """Remove finished jobs from the list"""

    bl_idname = "splatting.clear_finished"
    bl_label = "Clear Finished"

    def execute(self, context):
        engine.JOBS.forget_finished()
        return {"FINISHED"}


class SPLATTING_OT_open_folder(bpy.types.Operator):
    """Open the folder in the file browser"""

    bl_idname = "splatting.open_folder"
    bl_label = "Open Folder"

    path: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        if not os.path.isdir(self.path):
            self.report({"ERROR"}, f"Not found: {self.path}")
            return {"CANCELLED"}
        if sys.platform == "win32":
            os.startfile(self.path)  # noqa: S606
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", self.path])
        return {"FINISHED"}


ORPHANS: dict = dict(scanned=False, items=[])


class SPLATTING_OT_scan_orphans(bpy.types.Operator):
    """Find bake folders that no node in this file references"""

    bl_idname = "splatting.scan_orphans"
    bl_label = "Find Orphaned Bakes"

    def execute(self, context):
        ORPHANS["items"] = BakeStore(P.scene_dir()).orphans(engine.referenced_bakes())
        ORPHANS["scanned"] = True
        total = sum(o["size"] for o in ORPHANS["items"])
        self.report({"INFO"}, f"{len(ORPHANS['items'])} orphaned bakes, {human_size(total)}")
        return {"FINISHED"}


class SPLATTING_OT_delete_orphans(bpy.types.Operator):
    """Delete orphaned bake folders from disk"""

    bl_idname = "splatting.delete_orphans"
    bl_label = "Delete Orphaned Bakes"

    path: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"}, description="One folder; empty = all listed")

    def invoke(self, context, event):
        n = 1 if self.path else len(ORPHANS["items"])
        return context.window_manager.invoke_confirm(
            self, event, title=f"Delete {n} bake folder{'s' if n != 1 else ''} from disk?", confirm_text="Delete")

    def execute(self, context):
        # Re-check against the current tree right before deleting.
        current = {o["path"] for o in BakeStore(P.scene_dir()).orphans(engine.referenced_bakes())}
        targets = [self.path] if self.path else [o["path"] for o in ORPHANS["items"]]
        deleted = 0
        for p in targets:
            if p in current and os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
                deleted += 1
        ORPHANS["items"] = BakeStore(P.scene_dir()).orphans(engine.referenced_bakes())
        self.report({"INFO"}, f"Deleted {deleted} bake folder{'s' if deleted != 1 else ''}")
        return {"FINISHED"}


class SPLATTING_OT_refresh(bpy.types.Operator):
    """Re-scan media and bake folders"""

    bl_idname = "splatting.refresh"
    bl_label = "Refresh"

    def execute(self, context):
        from .core import media

        media._probe_cache.clear()
        engine.clear_caches()
        return {"FINISHED"}


class SPLATTING_OT_viewer_show(_NodeOp, bpy.types.Operator):
    """Show the viewer's current item in the Image Editor (opens one in this area if none is visible)"""

    bl_idname = "splatting.viewer_show"
    bl_label = "Show in Image Editor"

    def execute(self, context):
        from .nodes.viewer import refresh

        tree, node = self.get(context)
        if node is None:
            return {"CANCELLED"}
        label = refresh(node)
        self.report({"INFO"}, label)
        return {"FINISHED"}


class SPLATTING_OT_new_tree(bpy.types.Operator):
    """New Splatting tree: Media → Frame Scores → Pick Frames → Join (Combine Frames, + the Media's photos) → Attach
    Intrinsics → Features → Match → Global Mapper, with Viewers for the frames and the model"""

    bl_idname = "splatting.new_tree"
    bl_label = "New Scene Tree"

    def execute(self, context):
        tree = build_frames_tree("Splatting")
        add_sparse(tree)
        space = context.space_data
        if space and space.type == "NODE_EDITOR":
            space.tree_type = engine.TREE_IDNAME
            space.node_tree = tree
        return {"FINISHED"}


def build_frames_tree(name: str, media_path: str = "", folder: bool = False, blur_ratio: float = 0.6,
                      window: int = 31):
    """Videos: Frame Scores → Pick Frames, whose Selection is the blur test built from nodes (Sharpness ≥
    blur ratio × Rolling Median of Sharpness); Pick Frames' bake writes the frames. Photos skip the picking;
    both meet in a Join (named Combine Frames)."""
    tree = bpy.data.node_groups.new(name, engine.TREE_IDNAME)
    spec = {"Media": ("SplattingMediaNode", (0, 0)), "Frame Scores": ("SplattingFrameScoresNode", (300, 0)),
            "Rolling Median": ("SplattingRollingNode", (600, -260)), "Blur Ratio": ("SplattingMathNode", (800, -260)),
            "Sharp Enough": ("SplattingCompareNode", (1000, -200)),
            "Pick Frames": ("SplattingPickFramesNode", (1250, 0)),
            "Combine Frames": ("SplattingJoinNode", (1560, -60)), "Viewer": ("SplattingViewerNode", (1840, 0))}
    nodes = {}
    for label, (idn, loc) in spec.items():
        n = tree.nodes.new(idn)
        n.name = n.label = label
        n.location = loc
        nodes[label] = n
    media = nodes["Media"]
    if media_path:
        media.source = "FOLDER" if folder else "FILE"
        if folder:
            media.dirpath = media_path
        else:
            media.filepath = media_path
    nodes["Rolling Median"].inputs["window"].default_value = window
    ratio = nodes["Blur Ratio"]
    ratio.operation = "MULTIPLY"
    ratio.inputs["b"].default_value = blur_ratio
    nodes["Sharp Enough"].operation = "GREATER_EQUAL"
    links = [("Media", "videos", "Frame Scores", "videos"), ("Frame Scores", "frames", "Pick Frames", "frames"),
             ("Frame Scores", "sharpness", "Rolling Median", "array"), ("Rolling Median", "value", "Blur Ratio", "a"),
             ("Frame Scores", "sharpness", "Sharp Enough", "a"), ("Blur Ratio", "value", "Sharp Enough", "b"),
             ("Sharp Enough", "value", "Pick Frames", "selection"),
             ("Pick Frames", "frames", "Combine Frames", "frames"), ("Media", "photos", "Combine Frames", "frames"),
             ("Combine Frames", "frames", "Viewer", "data")]
    for a, out_id, b, in_id in links:
        tree.links.new(nodes[a].outputs[out_id], nodes[b].inputs[in_id])
    return tree


def add_sparse(tree, mapper: str = "SplattingGlobalMapperNode"):
    """After Combine Frames: Attach Intrinsics → Features → Match → mapper → a Viewer showing its cameras and
    points in the 3D viewport."""
    spec = {"Attach Intrinsics": ("SplattingAttachIntrinsicsNode", (1840, -420)),
            "Features": ("SplattingFeaturesNode", (2120, -420)), "Match": ("SplattingMatchNode", (2400, -420)),
            "Mapper": (mapper, (2680, -420)), "Model Viewer": ("SplattingViewerNode", (2960, -420))}
    nodes = {}
    for label, (idn, loc) in spec.items():
        n = tree.nodes.new(idn)
        n.name = n.label = label
        n.location = loc
        nodes[label] = n
    links = [(tree.nodes["Combine Frames"], "frames", "Attach Intrinsics", "frames"),
             ("Attach Intrinsics", "frames", "Features", "frames"), ("Features", "database", "Match", "database"),
             ("Match", "database", "Mapper", "database"), ("Mapper", "cameras", "Model Viewer", "data"),
             ("Mapper", "points", "Model Viewer", "data")]
    for a, out_id, b, in_id in links:
        tree.links.new((nodes[a] if isinstance(a, str) else a).outputs[out_id], nodes[b].inputs[in_id])
    return nodes


class SPLATTING_OT_link_viewer(bpy.types.Operator):
    """Link the clicked node's output to the Viewer; clicking the same node again moves on to its next output
    (Ctrl Shift click, as in Geometry Nodes and the Compositor)"""

    bl_idname = "splatting.link_viewer"
    bl_label = "Link to Viewer"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        tree = getattr(context.space_data, "edit_tree", None)
        return tree is not None and tree.bl_idname == engine.TREE_IDNAME

    def invoke(self, context, event):
        bpy.ops.node.select(location=(event.mouse_region_x, event.mouse_region_y), deselect_all=True)
        return self.execute(context)

    def execute(self, context):
        tree = context.space_data.edit_tree
        node = tree.nodes.active
        if node is None or not node.select or not engine.is_ours(node) or node.bl_idname == VIEWER:
            return {"PASS_THROUGH"}
        outs = [s for s in node.outputs if s.enabled and not s.hide]
        if not outs:
            return {"CANCELLED"}
        viewer = active_viewer(tree, node)
        data = _data_socket(viewer)
        now = [engine.source_socket(l) for l in data.links]
        k = next((i for i, s in enumerate(outs) if any(x is not None and x == s for x in now)), -1)
        for link in list(data.links):
            tree.links.remove(link)
        tree.links.new(outs[(k + 1) % len(outs)], data)
        tree["splatting_active_viewer"] = viewer.name
        engine.touch()
        return {"FINISHED"}


VIEWER = "SplattingViewerNode"


def active_viewer(tree, node):
    """The Viewer Ctrl Shift click links to: the one used last, else one this node already feeds, else the first,
    else a new one to the right of the node."""
    viewers = [n for n in tree.nodes if n.bl_idname == VIEWER and not n.mute]
    last = tree.nodes.get(tree.get("splatting_active_viewer", ""))
    if last is not None and last in viewers:
        return last
    for v in viewers:
        if any((s := engine.source_socket(l)) is not None and s.node == node for l in _data_socket(v).links):
            return v
    if viewers:
        return viewers[0]
    v = tree.nodes.new(VIEWER)
    v.location = (node.location.x + node.width + 80, node.location.y)
    return v


def _data_socket(viewer):
    return next(s for s in viewer.inputs if s.identifier == "data")


_keymaps: list = []


def register_keymaps():
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is None:  # background mode
        return
    from .nodes.groups import KEYMAP

    km = kc.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
    kmi = km.keymap_items.new(SPLATTING_OT_link_viewer.bl_idname, "LEFTMOUSE", "PRESS", ctrl=True, shift=True)
    _keymaps.append((km, kmi))
    for idname_, key, mods, props in KEYMAP:  # Blender's own group operators poll false in add-on trees
        kmi = km.keymap_items.new(idname_, key, "PRESS", **mods)
        for k, v in props.items():
            setattr(kmi.properties, k, v)
        _keymaps.append((km, kmi))


def unregister_keymaps():
    for km, kmi in _keymaps:
        km.keymap_items.remove(kmi)
    _keymaps.clear()


_timer_on = False


def ensure_timer():
    from . import runtime

    if not bpy.app.timers.is_registered(runtime.tick):
        bpy.app.timers.register(runtime.tick, first_interval=0.1, persistent=True)


CLASSES = [SPLATTING_OT_bake, SPLATTING_OT_free, SPLATTING_OT_cancel, SPLATTING_OT_cancel_all,
           SPLATTING_OT_clear_finished, SPLATTING_OT_open_folder, SPLATTING_OT_scan_orphans,
           SPLATTING_OT_delete_orphans, SPLATTING_OT_refresh, SPLATTING_OT_viewer_show, SPLATTING_OT_new_tree,
           SPLATTING_OT_link_viewer]
