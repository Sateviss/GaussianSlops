"""Open a scene in Blender with the frames tree on screen and start baking it (headed demo).

    blender <scene>.blend --python tools/demo.py -- <media file or folder> [--no-bake]

Uses the installed add-on (tools/dev_install.py). Lays out a Splatting node editor with the sidebar's
Splatting tab and an Image Editor for the Viewer, creates the tree "Frames" if the file has none, then
bakes Write frames. The window stays open; nothing is saved.
"""

import sys
import traceback
from pathlib import Path

import bpy

from bl_ext.user_default.splatting import engine, operators

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
media = next((str(Path(a).resolve()) for a in args if not a.startswith("--")), "")
bake = "--no-bake" not in args


def _window_region(area):
    return next(r for r in area.regions if r.type == "WINDOW")


def setup():
    try:
        tree = next(iter(engine.splatting_trees()), None)
        if tree is None:
            tree = operators.build_frames_tree("Frames", media, folder=Path(media).is_dir())
        win = bpy.context.window_manager.windows[0]
        screen = win.screen
        big = max(screen.areas, key=lambda a: a.width * a.height)
        with bpy.context.temp_override(window=win, area=big, region=_window_region(big)):
            bpy.ops.screen.area_split(direction="VERTICAL", factor=0.38)
        left, right = sorted([a for a in screen.areas if a.type == big.type], key=lambda a: a.x)[:2]
        left.type, right.type = "IMAGE_EDITOR", "NODE_EDITOR"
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
        if "Write frames" in tree.nodes:
            tree.nodes.active = tree.nodes["Write frames"]
        bpy.app.timers.register(lambda: _frame(win, right), first_interval=0.5)
        if bake and "Write frames" in tree.nodes:
            engine.bake(tree, "Write frames")
            operators.ensure_timer()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    return None


def _frame(win, area):
    with bpy.context.temp_override(window=win, area=area, region=_window_region(area)):
        bpy.ops.node.view_all()
    return None


bpy.app.timers.register(setup, first_interval=1.0)
