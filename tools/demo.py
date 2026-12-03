"""Open a scene in Blender with the frames tree on screen and start baking it (headed demo).

    blender <scene>.blend --python tools/demo.py -- <media file or folder> [--no-bake] [--math] [--sparse]

--math drives Pick Frames' fps from utility nodes (Value 2.5 × Math Multiply 2 = 5).
--sparse adds Attach Intrinsics → Features → Match → Global Mapper → Model Viewer, bakes the mapper and shows the
cameras and points in a 3D viewport.

Uses the installed add-on (tools/dev_install.py). Lays out a Splatting node editor with the sidebar's
Splatting tab and an Image Editor for the Viewer, creates the tree "Frames" if the file has none, then
bakes Pick Frames. The window stays open; nothing is saved.
"""

import sys
import traceback
from pathlib import Path

import bpy

from bl_ext.user_default.splatting import engine, operators

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
media = next((str(Path(a).resolve()) for a in args if not a.startswith("--")), "")
bake = "--no-bake" not in args
sparse = "--sparse" in args


def _window_region(area):
    return next(r for r in area.regions if r.type == "WINDOW")


def setup():
    try:
        tree = next(iter(engine.splatting_trees()), None)
        if tree is None:
            tree = operators.build_frames_tree("Frames", media, folder=Path(media).is_dir())
            if "--math" in args:
                pick = tree.nodes["Pick Frames"]
                value = tree.nodes.new("SplattingValueNode")
                value.value, value.location = 2.5, (pick.location.x - 520, pick.location.y - 330)
                mul = tree.nodes.new("SplattingMathNode")
                mul.operation, mul.location = "MULTIPLY", (pick.location.x - 300, pick.location.y - 330)
                next(s for s in mul.inputs if s.identifier == "b").default_value = 2.0
                tree.links.new(value.outputs["value"], next(s for s in mul.inputs if s.identifier == "a"))
                tree.links.new(mul.outputs["value"], next(s for s in pick.inputs if s.identifier == "fps"))
            if sparse:
                nodes = operators.add_sparse(tree)
                nodes["Attach Intrinsics"].inputs["focal_factor"].default_value = 0.7
        win = bpy.context.window_manager.windows[0]
        screen = win.screen
        big = max(screen.areas, key=lambda a: a.width * a.height)
        with bpy.context.temp_override(window=win, area=big, region=_window_region(big)):
            bpy.ops.screen.area_split(direction="VERTICAL", factor=0.38)
        left, right = sorted([a for a in screen.areas if a.type == big.type], key=lambda a: a.x)[:2]
        left.type, right.type = "IMAGE_EDITOR", "NODE_EDITOR"
        if sparse:
            with bpy.context.temp_override(window=win, area=left, region=_window_region(left)):
                bpy.ops.screen.area_split(direction="HORIZONTAL", factor=0.5)
            top = max((a for a in screen.areas if a.type == "IMAGE_EDITOR"), key=lambda a: a.y)
            top.type = "VIEW_3D"
        sp = right.spaces.active
        sp.tree_type = engine.TREE_IDNAME
        sp.node_tree = tree
        sp.show_region_ui = True
        for r in right.regions:
            if r.type == "UI":
                try:
                    r.active_panel_category = "Splatting"
                except (AttributeError, TypeError):
                    pass
        for n in tree.nodes:
            n.select = False
        if "Pick Frames" in tree.nodes:
            tree.nodes.active = tree.nodes["Pick Frames"]
        bpy.app.timers.register(lambda: _frame(win, right), first_interval=0.5)
        target = "Mapper" if sparse and "Mapper" in tree.nodes else "Pick Frames"
        if bake and target in tree.nodes:
            engine.bake(tree, target)
            operators.ensure_timer()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    return None


def _frame(win, area):
    with bpy.context.temp_override(window=win, area=area, region=_window_region(area)):
        bpy.ops.node.view_all()
    return None


bpy.app.timers.register(setup, first_interval=1.0)
