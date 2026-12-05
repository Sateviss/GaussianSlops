"""Splatting: video and photos → COLMAP → Gaussian splats as a bakeable node tree (BLENDER_PLAN.md).

The add-on (this package) uses only bpy, numpy and the standard library; heavy work runs in worker
subprocesses (`python -m splatting_worker <job.json>`) from the worker environment set in the preferences.
"""

import bpy

from . import engine, nodes, operators, prefs, runtime, sockets, thumbnails, tree, ui

# Value socket variants are created while the node modules load, so collect sockets after importing them.
# The tree type registers last: registering a node class updates every tree of that type, and a tree whose
# nodes aren't all defined yet crashes Blender when update() reads their sockets (enabling the add-on with a
# Splatting tree in the open file).
_CLASSES = [*sockets.all_classes(), *nodes.CLASSES, *prefs.CLASSES, *operators.CLASSES, *ui.CLASSES, *tree.CLASSES]


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.NODE_MT_add.append(ui.draw_add_menu)
    bpy.types.STATUSBAR_HT_header.append(ui.draw_statusbar)
    bpy.app.handlers.load_post.append(runtime.on_load_post)
    bpy.app.handlers.save_post.append(runtime.on_save_post)
    bpy.app.handlers.frame_change_post.append(nodes.viewer.on_frame_change)
    bpy.app.handlers.depsgraph_update_post.append(nodes.cameras.on_depsgraph_update)
    nodes.viewer.register_overlay()
    thumbnails.register()
    operators.register_keymaps()
    operators.ensure_timer()


def unregister():
    engine.JOBS.cancel_all()
    operators.unregister_keymaps()
    nodes.viewer.unregister_overlay()
    thumbnails.unregister()
    if bpy.app.timers.is_registered(runtime.tick):
        bpy.app.timers.unregister(runtime.tick)
    for lst, fn in ((bpy.app.handlers.load_post, runtime.on_load_post),
                    (bpy.app.handlers.save_post, runtime.on_save_post),
                    (bpy.app.handlers.frame_change_post, nodes.viewer.on_frame_change),
                    (bpy.app.handlers.depsgraph_update_post, nodes.cameras.on_depsgraph_update)):
        if fn in lst:
            lst.remove(fn)
    bpy.types.STATUSBAR_HT_header.remove(ui.draw_statusbar)
    bpy.types.NODE_MT_add.remove(ui.draw_add_menu)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
