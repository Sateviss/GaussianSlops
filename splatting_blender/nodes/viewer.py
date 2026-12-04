"""Viewer node: shows whatever is plugged in (BLENDER_PLAN.md §7 Utility).

The Data socket takes any number of links. Raster-like handles go to the Image Editor with an item slider:
Frames → the images; Video Frames and Media → frames grabbed with ffmpeg; Arrays → one plot with a panel per
array and group, stacked in link order, drawn by the worker's Python with matplotlib in the background
(`python -m splatting_worker --plot`, cached per set of arrays); a single Array whose bake made plots shows
those. Arrays and numbers are also summarised on the node. Cameras and Points become objects in the 3D viewport
(scene3d.py); a matched Database shows its match-matrix plot; Depth Maps go to the Image Editor coloured (near =
warm, far = cool). Several image inputs (Frames, Depth Maps, …) show side by side, each with a caption, the same
frame of each (matched by capture and file name, else by position).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import bpy

from .. import engine
from .. import prefs as P
from .. import scene3d
from ..core import arrays
from ..sockets import idname, shape_for
from .base import SplattingNode

IMAGE_NAME = "Splatting Viewer"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _root(h: dict, c: dict) -> Path:
    return Path(h.get("bake_dir") or "")


def _fmt(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def frame_attributes(h: dict, c: dict, k: int) -> list[str]:
    """Text lines for the Show Frame Attributes overlay: what the Frames link says about frame k of capture c."""
    names = c.get("names", [])
    lines = [f"{c['id']}/{names[k]}", f"frame {k + 1} of {len(names)} · {c.get('kind', 'frames')}"
             f" · {(h.get('space') or {}).get('kind', 'raw')} space"]
    if c.get("width") and c.get("height"):
        lines.append(f"size {c['width']}×{c['height']}")
    times, idx = c.get("times") or [], c.get("indices") or []
    if k < len(times) and times[k] is not None:
        lines.append(f"time {times[k]:.3f} s" + (f" · video frame {idx[k]}" if k < len(idx) else ""))
    for key, title in (("exif", "EXIF"), ("intrinsics", "Intrinsics")):
        d = c.get(key)
        if d:
            lines.append(f"{title}: " + " · ".join(f"{a} {_fmt(v)}" for a, v in d.items()))
    return lines


def items(h: dict | None) -> list[tuple]:
    """(label, kind, payload, attributes): kind 'file' → path, 'video' → (video path, seconds); attributes = text
    lines about a frame (None for anything else)."""
    if not h:
        return []
    t = h.get("type")
    out = []
    if t in ("frames", "views"):
        for c in h.get("captures", []):
            d = _root(h, c) / c["dir"]
            out += [(f"{c['id']}/{n}", "file", d / n, frame_attributes(h, c, k))
                    for k, n in enumerate(c.get("names", []))]
    elif t == "depth_maps":
        d = _root(h, h) / h.get("dir", "depth")
        rel = h.get("kind") == "relative"
        out = [(k, "depth", (d / f"{k}.npy", rel)) for k in h.get("keys", [])]
    elif t == "array":
        out = [(g["id"], "file", _root(h, g) / g["plot"]) for g in h.get("groups", []) if g.get("plot")]
        if not out and h.get("groups"):
            out = [("plot", "plot", [("", h)])]
    elif t == "database" and h.get("plot"):
        out = [("matches", "file", _root(h, h) / h["plot"])]
    elif t == "video_frames":
        for c in h.get("captures", []):
            dur = float(c.get("probe", {}).get("duration") or 0)
            out += [(f"{c['id']} · {s:.0f} s", "video", (c["path"], float(s))) for s in range(int(dur) + 1)]
    elif t == "media":
        for c in h.get("captures", []):
            if c["kind"] == "photos":
                out += [(f"{c['id']}/{f}", "file", Path(c["dir"]) / f) for f in c["files"]]
            else:
                dur = float(c.get("probe", {}).get("duration") or 0)
                out += [(f"{c['id']} · {s:.0f} s", "video", (c["path"], float(s))) for s in range(int(dur) + 1)]
    return out


def sources(node) -> list[tuple[str, dict]]:
    """(name, handle) per link into the Data socket, in link order. The name is the source node's label, plus
    the output's name when the node has several outputs."""
    res = engine.results(node.id_data)
    out = []
    for sock in node.inputs:
        if sock.identifier != "data":
            continue
        for link in engine._input_links(sock):
            src = engine.source_socket(link)
            if src is None or src.node.mute or not engine.is_ours(src.node):
                continue
            r = res.get(src.node.name)
            h = r.outputs.get(src.identifier) if r else None
            if h is None:
                continue
            if not h.get("ready") and hasattr(src.node, "live_output"):  # a running bake's latest snapshot
                h = src.node.live_output(src.identifier, r) or h
            name = src.node.label or src.node.name
            if len(src.node.outputs) > 1:
                name = f"{name} · {src.name}"
            out.append((name, h))
    return out


IMAGE_KINDS = ("file", "depth", "video")


def frame_key(label: str) -> str:
    """"cap/000018.jpg" and "cap/000018" (a depth map) name the same frame."""
    head, _sep, tail = label.rpartition("/")
    return f"{head}/{tail.rsplit('.', 1)[0]}" if head else label


def side_by_side(entries: list[tuple[str, dict]]) -> list[tuple] | None:
    """Several inputs with images: one item per frame of the first, showing that frame of every input side by
    side (kind 'side', payload = [(caption, kind, payload)]; a frame an input lacks is a blank panel)."""
    imgs = []
    for name, h in entries:
        its = [it for it in items(h) if it[1] in IMAGE_KINDS]
        if its:
            imgs.append((name, its))
    if len(imgs) < 2:
        return None
    lookup = [{frame_key(it[0]): it for it in its} for _name, its in imgs]
    out = []
    for k, first in enumerate(imgs[0][1]):
        key, panels = frame_key(first[0]), []
        for (name, its), by_key in zip(imgs, lookup):
            it = by_key.get(key) or (its[k] if k < len(its) and len(its) == len(imgs[0][1]) else None)
            panels.append((f"{name}: {it[0]}" if it else f"{name}: no {key}", it[1] if it else None,
                           it[2] if it else None))
        out.append((first[0], "side", panels, *first[3:]))
    return out


def all_items(entries: list[tuple[str, dict]]) -> list[tuple[str, str, object]]:
    """Items of every connected handle. Several Arrays → one stacked plot of all of them; several image inputs
    → their images side by side."""
    arrs = [(n, h) for n, h in entries if arrays.is_array(h)]
    if len(arrs) > 1 and len(arrs) == len(entries):
        if not all(h.get("ready") for _n, h in arrs):
            return []
        return [("stacked plot of " + ", ".join(n for n, _h in arrs), "plot", arrs)]
    side = side_by_side(entries) if len(entries) > 1 else None
    if side:
        return side
    if len(entries) == 1:
        name, h = entries[0]
        return [(label, kind, [(name, h)] if kind == "plot" else payload, *rest)
                for label, kind, payload, *rest in items(h)]
    out = []
    for name, h in entries:
        out += [(f"{name}: {label}", kind, [(name, h)] if kind == "plot" else payload, *rest)
                for label, kind, payload, *rest in items(h)]
    return out


def grab_frame(video: str, seconds: float) -> Path | None:
    ffmpeg = P.tool("ffmpeg")
    if not ffmpeg:
        return None
    key = hashlib.sha1(f"{video}|{seconds:.4f}".encode()).hexdigest()[:16]
    out = Path(bpy.app.tempdir or ".") / "splatting_viewer" / f"{key}.jpg"
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-v", "error", "-ss", f"{seconds:.4f}", "-i", video, "-frames:v", "1",
                        "-vf", "scale='min(1600,iw)':-2", "-q:v", "3", "-y", str(out)],
                       capture_output=True, timeout=60, creationflags=_NO_WINDOW)
    return out if out.is_file() else None


def depth_picture(npy: Path, relative: bool) -> Path | None:
    """A depth map coloured near = warm, far = cool (core/depthviz.py), cached as PNG in Blender's temp folder."""
    import numpy as np

    from ..core import depthviz

    try:
        st = npy.stat()
    except OSError:
        return None
    key = hashlib.sha1(f"{npy}|{st.st_mtime_ns}|{relative}".encode()).hexdigest()[:16]
    out = Path(bpy.app.tempdir or ".") / "splatting_viewer" / f"depth_{key}.png"
    if not out.is_file():
        depthviz.write_png(out, depthviz.colourise(np.load(npy), relative))
    return out


def item_path(kind: str, payload) -> Path | None:
    """The image file of one item (a depth map coloured, a video frame grabbed)."""
    if kind == "file":
        return Path(payload)
    if kind == "depth":
        return depth_picture(*payload)
    if kind == "video":
        return grab_frame(*payload)
    return None


SIDE_HEIGHT = 960  # panels are scaled to the tallest input's height, at most this
CAPTION = 40  # px band above the panels
GAP = 8


def compose(panels: list[tuple[str, Path | None]]) -> Path | None:
    """The panels side by side at one height, each with its caption above it, as a PNG in Blender's temp folder
    (cached by file and time). Blender's own imbuf loads, resizes and writes; blf writes the captions."""
    import blf
    import imbuf
    import numpy as np

    stamp = []
    for _c, p in panels:
        try:
            stamp.append(f"{p}|{Path(p).stat().st_mtime_ns}" if p else "-")
        except OSError:
            stamp.append(f"{p}|gone")
    key = hashlib.sha1("|".join([*stamp, *(c for c, _p in panels)]).encode()).hexdigest()[:16]
    out = Path(bpy.app.tempdir or ".") / "splatting_viewer" / f"side_{key}.png"
    if out.is_file():
        return out
    bufs = []
    for _c, p in panels:
        try:
            ib = imbuf.load(str(p)) if p and Path(p).is_file() else None
        except (OSError, ValueError):
            ib = None
        bufs.append(ib)
    if not any(bufs):
        return None
    h = min(SIDE_HEIGHT, max(b.size[1] for b in bufs if b))
    arrs = []
    for ib in bufs:
        if ib is None:
            arrs.append(np.full((h, h * 9 // 16, 4), (40, 40, 40, 255), np.uint8))
            continue
        if ib.buffer_type != "BYTE":
            ib.convert_buffer_type("BYTE")
        # Enlarged (a 256 px depth map): keep the cells sharp; shrunk: smooth.
        ib.resize((max(1, round(ib.size[0] * h / ib.size[1])), h), method="FAST" if h > ib.size[1] else "BILINEAR")
        with ib.with_buffer() as mv:
            a = np.array(mv, dtype=np.uint8)
        ib.free()
        if a.ndim == 2:
            a = a[:, :, None]
        if a.shape[2] < 3:
            a = np.repeat(a[:, :, :1], 3, axis=2)
        if a.shape[2] == 3:
            a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], axis=2)
        arrs.append(a)
    width = sum(a.shape[1] for a in arrs) + GAP * (len(arrs) - 1)
    canvas = np.full((h + CAPTION, width, 4), (24, 24, 24, 255), np.uint8)  # rows run bottom to top
    x, starts = 0, []
    for a in arrs:
        canvas[:h, x:x + a.shape[1]] = a
        starts.append(x)
        x += a.shape[1] + GAP
    ib = imbuf.new((width, h + CAPTION))
    with ib.with_buffer(write=True) as mv:
        np.asarray(mv)[...] = canvas
    font = 0
    blf.size(font, 22)
    with blf.bind_imbuf(font, ib):
        blf.color(font, 1.0, 1.0, 1.0, 1.0)
        for (caption, _p), x0, a in zip(panels, starts, arrs):
            blf.enable(font, blf.CLIPPING)
            blf.clipping(font, x0, h, x0 + a.shape[1] - 6, h + CAPTION)
            blf.position(font, x0 + 8, h + 12, 0)
            blf.draw_buffer(font, caption)
            blf.disable(font, blf.CLIPPING)
    out.parent.mkdir(parents=True, exist_ok=True)
    imbuf.write(ib, filepath=str(out))
    ib.free()
    return out if out.is_file() else None


def show_image(path: Path) -> None:
    img = bpy.data.images.get(IMAGE_NAME)
    if img is None:
        img = bpy.data.images.load(str(path), check_existing=False)
        img.name = IMAGE_NAME
    elif bpy.path.abspath(img.filepath) != str(path):
        img.filepath = str(path)
        img.reload()
    _show_in_editors(img)


def _show_in_editors(img) -> None:
    wm = bpy.context.window_manager
    for w in wm.windows if wm else []:
        for a in w.screen.areas:
            if a.type == "IMAGE_EDITOR":
                a.spaces.active.image = img
                a.tag_redraw()


_plots: dict = {}  # png path → running Popen
_failed: dict = {}  # png path → its log
_wanted: Path | None = None  # the plot the user asked for last: shown when it's ready


def _plot_dir() -> Path:
    d = Path(bpy.app.tempdir or ".") / "splatting_viewer"
    d.mkdir(parents=True, exist_ok=True)
    return d


def show_plot(entries: list[tuple[str, dict]]) -> str:
    """Show the arrays' stacked plot; start drawing it in the background when there is none yet. Returns a
    status."""
    global _wanted
    sig = "|".join(f"{n}|{h.get('hash')}|{h.get('bake_dir')}" for n, h in entries)
    key = hashlib.sha1(sig.encode()).hexdigest()[:16]
    png = _plot_dir() / f"plot_{key}.png"
    _wanted = png
    if png.is_file():
        show_image(png)
        return ""
    if png in _plots:
        return "drawing the plot…"
    if png in _failed:
        return f"plot failed, see {_failed[png]}"
    python = P.tool("python")
    if not python:
        return "no worker Python to plot with (Preferences → Setup)"
    spec = arrays.plot_spec(entries, _plot_dir() / "values", png)
    spec_path = png.with_suffix(".json")
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
    with open(png.with_suffix(".log"), "w", encoding="utf-8") as log:
        _plots[png] = subprocess.Popen([python, "-m", "splatting_worker", "--plot", str(spec_path)], stdout=log,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                       creationflags=_NO_WINDOW)
    return "drawing the plot…"


def poll_plots() -> bool:
    """Timer: show a plot the user is waiting for once its process is done. True while any is running."""
    for png, proc in list(_plots.items()):
        if proc.poll() is None:
            continue
        del _plots[png]
        if png == _wanted:
            if png.is_file():
                show_image(png)
        if not png.is_file():
            _failed[png] = png.with_suffix(".log")
    return bool(_plots)


def plot_status() -> tuple[str, str] | None:
    """(text, icon) for the node while the wanted plot is drawing or after it failed."""
    if _wanted in _plots:
        return "drawing the plot…", "TIME"
    if _wanted in _failed:
        return f"plot failed: {_failed[_wanted]}", "ERROR"
    return None


# ---- Show Frame Attributes: text drawn over the Viewer's image in every Image Editor ----------------------

OVERLAY = {"lines": []}
_overlay_handle = None


def _redraw_image_editors() -> None:
    wm = bpy.context.window_manager
    for w in wm.windows if wm else []:
        for a in w.screen.areas:
            if a.type == "IMAGE_EDITOR":
                a.tag_redraw()


def draw_overlay():
    """POST_PIXEL draw handler of the Image Editor: the shown frame's attributes, top left, on a dark box."""
    lines = OVERLAY["lines"]
    space, region = bpy.context.space_data, bpy.context.region
    if not lines or space is None or getattr(space, "image", None) is None or space.image.name != IMAGE_NAME:
        return
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader

    ui = bpy.context.preferences.system.ui_scale
    font, size = 0, 12 * ui
    blf.size(font, size)
    step, pad = size * 1.45, 8 * ui
    width = max(blf.dimensions(font, line)[0] for line in lines)
    x0, top = 10 * ui, region.height - 10 * ui
    y0 = top - step * len(lines) - pad
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    box = [(x0, y0), (x0 + width + 2 * pad, y0), (x0 + width + 2 * pad, top), (x0, top)]
    batch = batch_for_shader(shader, "TRIS", {"pos": box}, indices=[(0, 1, 2), (0, 2, 3)])
    gpu.state.blend_set("ALPHA")
    shader.uniform_float("color", (0.0, 0.0, 0.0, 0.6))
    batch.draw(shader)
    gpu.state.blend_set("NONE")
    blf.color(font, 1.0, 1.0, 1.0, 1.0)
    y = top - pad - size
    for line in lines:
        blf.position(font, x0 + pad, y, 0)
        blf.draw(font, line)
        y -= step


def register_overlay():
    global _overlay_handle
    if _overlay_handle is None:
        _overlay_handle = bpy.types.SpaceImageEditor.draw_handler_add(draw_overlay, (), "WINDOW", "POST_PIXEL")


def unregister_overlay():
    global _overlay_handle
    if _overlay_handle is not None:
        bpy.types.SpaceImageEditor.draw_handler_remove(_overlay_handle, "WINDOW")
        _overlay_handle = None


def refresh(node) -> str:
    """Show the node's current item. Returns its label (or a reason it can't)."""
    OVERLAY["lines"] = []
    entries = sources(node)
    its = all_items(entries)
    look = None
    if node.look_through:
        look = (its[max(0, min(node.index, len(its) - 1))][0] if its else None, node.index)
    shown = scene3d.show(node.name, entries, node.colour_by_array, look, node.show_frustums, node.splats_as_dots)
    if not its:
        if look is not None and (cams := _cameras(entries)):
            return str(scene3d.load_npz(cams)["names"][scene3d.camera_index(cams, None, node.index)])
        if shown:
            return f"in the 3D viewport: {', '.join(shown)}"
        return "input not baked yet" if any(not h.get("ready") for _n, h in entries) else "nothing to show"
    label, kind, payload, *rest = its[max(0, min(node.index, len(its) - 1))]
    attrs = rest[0] if rest else None
    OVERLAY["lines"] = list(attrs) if (node.show_attributes and attrs) else []
    _redraw_image_editors()
    if kind == "plot":
        try:
            return show_plot(payload) or label
        except (arrays.ArrayError, OSError) as e:
            return str(e)
    if kind == "side":
        path = compose([(caption, item_path(k, p) if k else None) for caption, k, p in payload])
    else:
        path = item_path(kind, payload)
    if path is None or not Path(path).is_file():
        return f"missing: {label}"
    show_image(Path(path))
    return label


def _on_index(self, context):
    refresh(self)


def _cameras(entries: list[tuple[str, dict]]) -> dict | None:
    return next((h for _n, h in entries if h.get("type") in scene3d.CAMERA_TYPES and h.get("ready")
                 and h.get("n") != 0), None)


def _on_look_through(self, context):
    if not self.look_through:
        scene3d.set_camera_view(False)
    refresh(self)
    if self.look_through and _cameras(sources(self)):
        scene3d.set_camera_view(True)


class SplattingViewerNode(SplattingNode, bpy.types.Node):
    """Show the connected data: images and plots in the Image Editor, cameras and points in the 3D viewport"""

    bl_idname = "SplattingViewerNode"
    bl_label = "Viewer"
    bl_icon = "HIDE_OFF"

    node_type = "viewer"
    kind = "LAZY"
    inputs_def = (("data", "Data", "any", True),)
    input_tips = {"data": "Anything, any number of links: images go to the Image Editor; several Arrays are "
                          "drawn as one plot, stacked in link order; Arrays and numbers are summarised here"}

    index: bpy.props.IntProperty(name="Item", default=0, min=0, update=_on_index,
                                 description="Which frame or plot to show in the Image Editor")
    show_attributes: bpy.props.BoolProperty(
        name="Show Frame Attributes", default=False, update=_on_index,
        description="Write what the Frames link knows about the shown frame (capture, size, time, EXIF, "
                    "intrinsics) over the image in the Image Editor")
    colour_by_array: bpy.props.BoolProperty(
        name="Colour by Array", default=False, update=_on_index,
        description="Colour the points by the first Array linked here that was measured on them (blue = low, "
                    "yellow = high, over its 1st–99th percentile) instead of their own colours")
    splats_as_dots: bpy.props.BoolProperty(
        name="Show as Dots", default=False, update=_on_index,
        description="Draw the linked Splats as plain Blender points (one dot per Gaussian that isn't nearly "
                    "transparent, in its base colour) instead of Gaussian splats: much lighter on a big scene")
    show_frustums: bpy.props.BoolProperty(
        name="Show Frustums", default=True, update=_on_index,
        description="Draw a frustum per frame of the linked Cameras (off: none, e.g. on a big scene; Look Through "
                    "Camera still works)")
    look_through: bpy.props.BoolProperty(
        name="Look Through Camera", default=False, update=_on_look_through,
        description="A Blender camera at the shown frame of the linked Cameras, with COLMAP's focal length and "
                    "principal point and the original image as its background, made the scene camera, and the "
                    "3D viewports put into camera view (Numpad 0 goes back to it). Sets the render size to the "
                    "frame's. Lens distortion is not modelled, so points can be a few pixels off near the edges")
    follow_timeline: bpy.props.BoolProperty(name="Follow Timeline", default=False,
                                            description="Step through the items with the timeline: "
                                                        "item = current frame − scene start frame")

    def sync_sockets(self):
        # Viewers saved with a single-link Data socket: replace it by a multi-link one, keeping the link.
        old = next((s for s in self.inputs if s.identifier == "data"), None)
        if old is not None and not old.is_multi_input:
            froms = [l.from_socket for l in old.links]
            self.inputs.remove(old)
            new = self.inputs.new(idname("any"), "Data", identifier="data", use_multi_input=True)
            new.display_shape = shape_for(new.bl_idname)
            for f in froms:
                self.id_data.links.new(f, new)
        super().sync_sockets()

    def free(self):
        scene3d.remove_all(self.name)  # deleting the Viewer takes its 3D objects with it
        super().free()

    def hashed_settings(self, values):
        return {}

    def compute(self, inputs, values):
        return {}, {}

    def draw_settings(self, context, layout):
        entries = sources(self)
        if not entries:
            layout.label(text="connect anything", icon="INFO")
            return
        its = all_items(entries)
        waiting = False
        for name, h in entries:
            box = layout.column(align=True)
            if "value" in h:
                v = h["value"]
                box.label(text=f"{name}: {v:.6g}" if isinstance(v, float) else f"{name}: {v}")
                continue
            kind = arrays.describe(h) if arrays.is_array(h) and h.get("ready") else h.get("type")
            box.label(text=f"{name}: {kind}" if len(entries) > 1 else str(kind))
            if not h.get("ready"):
                box.label(text="    not baked yet", icon="TIME")
                waiting = True
            elif h.get("type") == "depth_maps":
                what = "relative (larger = closer)" if h.get("kind") == "relative" else "depth in model units"
                box.label(text=f"    {h.get('n', 0):,} maps, {what} → Image Editor (near warm, far cool)",
                          icon="IMAGE_ZDEPTH")
            elif h.get("type") in ("cameras", "views", "points", "markers", "splats"):
                what = {"cameras": "frames", "views": "frames", "points": "points", "markers": "markers",
                        "splats": "Gaussians"}[h["type"]]
                live = " (training, latest snapshot)" if h.get("live") else ""
                box.label(text=f"    {h.get('n', 0):,} {what}{live} → 3D viewport ({scene3d.COLLECTION})", icon="VIEW3D")
                if h["type"] == "points":
                    if scene3d.point_arrays(h, entries):
                        box.prop(self, "colour_by_array")
                elif h["type"] == "splats":
                    box.prop(self, "splats_as_dots")
            elif arrays.is_array(h):
                try:
                    rows = arrays.summary_rows(h)
                    for gid, stats in rows[:8]:
                        box.label(text="  " + gid)
                        box.label(text="      " + stats)
                    if len(rows) > 8:
                        box.label(text=f"  … {len(rows) - 8} more")
                except arrays.ArrayError as e:
                    box.label(text=str(e), icon="ERROR")
        cams = _cameras(entries)
        if cams:
            layout.prop(self, "show_frustums")
            layout.prop(self, "look_through", icon="OUTLINER_OB_CAMERA")
        if not its:
            if waiting:
                layout.label(text="nothing to show until the inputs are baked", icon="TIME")
            if cams and self.look_through:
                n = int(cams.get("n") or 0)
                if n > 1:
                    row = layout.row(align=True)
                    row.prop(self, "index", slider=False)
                    row.label(text=f"/ {n - 1}")
                    layout.prop(self, "follow_timeline")
            return
        if any(kind == "plot" for _l, kind, *_rest in its):
            st = plot_status()
            if st:
                layout.label(text=st[0], icon=st[1])
        if len(its) > 1:
            row = layout.row(align=True)
            row.prop(self, "index", slider=False)
            row.label(text=f"/ {len(its) - 1}")
            layout.prop(self, "follow_timeline")
        if any(h.get("type") == "frames" for _n, h in entries):
            layout.prop(self, "show_attributes")
            layout.label(text=its[max(0, min(self.index, len(its) - 1))][0])
        op = layout.operator("splatting.viewer_show", text="Show in Image Editor", icon="IMAGE")
        op.tree, op.node = self.id_data.name, self.name

    def draw_status(self, context, layout, full):
        pass


_last_sig: dict = {}


_last_viewers: set | None = None


def remove_orphans() -> None:
    """Remove 3D objects of Viewers that no longer exist (deleted before this cleanup ran, or renamed)."""
    global _last_viewers
    names = {n.name for t in engine.splatting_trees() for n in t.nodes if n.bl_idname == SplattingViewerNode.bl_idname}
    if names == _last_viewers:
        return
    _last_viewers = names
    col = bpy.data.collections.get(scene3d.COLLECTION)
    for prefix in {o.name.split(": ", 1)[0] for o in (col.objects if col else []) if "splatting_hash" in o} - names:
        scene3d.remove_all(prefix)


def refresh_viewers():
    """Called from the timer: re-show a viewer when its inputs changed (e.g. a bake just finished)."""
    remove_orphans()
    for tree in engine.splatting_trees():
        for n in tree.nodes:
            if n.bl_idname != SplattingViewerNode.bl_idname:
                continue
            entries = sources(n)
            sig = tuple((name, h.get("hash"), bool(h.get("ready"))) for name, h in entries), n.index
            key = n.as_pointer()
            if _last_sig.get(key) != sig:
                _last_sig[key] = sig
                if not any(s.is_linked for s in n.inputs):
                    scene3d.remove_all(n.name)  # every link removed: nothing to show
                elif all(h.get("ready") for _n, h in entries):
                    try:
                        refresh(n)
                    except Exception:  # noqa: BLE001 - one broken Viewer must not stop the others
                        import traceback

                        traceback.print_exc()


@bpy.app.handlers.persistent
def on_frame_change(scene, depsgraph=None):
    for tree in engine.splatting_trees():
        for n in tree.nodes:
            if n.bl_idname == SplattingViewerNode.bl_idname and n.follow_timeline:
                i = max(0, scene.frame_current - scene.frame_start)
                if n.index != i:
                    n.index = i


CLASSES = [SplattingViewerNode]
