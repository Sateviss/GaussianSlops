"""The timer that drives everything outside draw(): job queue, node colours, viewers, redraws."""

from __future__ import annotations

import bpy

from . import engine
from . import prefs as P

_last = dict(gen=-1, rev=-1, plots=False)


def redraw():
    wm = bpy.context.window_manager
    if wm is None:
        return
    for w in wm.windows:
        for a in w.screen.areas:
            if a.type in ("NODE_EDITOR", "IMAGE_EDITOR", "STATUSBAR"):
                a.tag_redraw()


def step() -> bool:
    """One tick; returns True when something changed. Headless tests call this in a loop."""
    from .nodes.base import refresh_colors
    from .nodes.curves import poll_curves
    from .nodes.viewer import poll_plots, refresh_viewers

    engine.JOBS.max_cpu_jobs = max(1, int(getattr(P.prefs(), "max_cpu_jobs", 2)))
    changed = engine.JOBS.tick()
    if poll_curves():  # a Float Curve was edited: its widget gives no update callback
        engine.touch()
    plotting = poll_plots()
    if plotting != _last["plots"]:  # a plot started or finished: redraw the node's status
        _last["plots"] = plotting
        changed = True
    if changed or engine.generation() != _last["gen"] or engine.JOBS.revision != _last["rev"]:
        refresh_colors()
        refresh_viewers()
        _last.update(gen=engine.generation(), rev=engine.JOBS.revision)
        return True
    if engine.JOBS.busy:
        refresh_viewers()  # live snapshots of running bakes (Train Splats' Update Every); unchanged ones are skipped
    return False


def tick():
    try:
        if step():
            redraw()
    except Exception:  # noqa: BLE001 - never let the timer die
        import traceback

        traceback.print_exc()
    from .nodes.curves import ANY

    return 0.25 if engine.JOBS.busy or _last["plots"] or ANY[0] else 1.0


def run_until_idle(timeout: float = 3600.0, poll: float = 0.25) -> None:
    """Headless: tick until no job is queued or running."""
    import time

    t0 = time.time()
    step()
    while engine.JOBS.busy:
        if time.time() - t0 > timeout:
            raise TimeoutError("bakes did not finish in time")
        time.sleep(poll)
        step()
    step()


@bpy.app.handlers.persistent
def on_load_post(*_args):
    engine.clear_caches()
    sync_sockets()


def sync_sockets():
    """Bring saved nodes' socket names and tooltips up to date with the add-on."""
    from .sockets import interface_type, interface_types

    valid = interface_types()
    for tree in engine.splatting_trees():  # group interfaces: only the types the socket type menu offers
        for item in tree.interface.items_tree:
            # bl_socket_idname: socket_type reads "" for a type the menu doesn't offer
            if item.item_type == "SOCKET" and item.bl_socket_idname not in valid:
                item.socket_type = interface_type(item.bl_socket_idname)
    for tree in engine.splatting_trees():
        for n in list(tree.nodes):  # a copy: replaced node types (Join) swap nodes while this runs
            if engine.is_ours(n):
                n.sync_sockets()


@bpy.app.handlers.persistent
def on_save_post(*_args):
    # Saving to another folder moves the scene folder (bakes are next to the .blend).
    engine.clear_caches()
