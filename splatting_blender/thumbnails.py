"""Thumbnails on nodes whose output is images (Frames, Views, Depth Maps), as the Compositor shows previews on its
nodes. Blender's own preview collections (`bpy.utils.previews`) load and scale the picture; the node's own
`show_preview` flag (Blender's, on every node) switches it; a collapsible panel folds it away."""

from __future__ import annotations

from pathlib import Path

import bpy.utils.previews

IMAGE_TYPES = ("frames", "views", "depth_maps")
_pcoll = None


def register():
    global _pcoll
    _pcoll = bpy.utils.previews.new()


def unregister():
    global _pcoll
    if _pcoll is not None:
        bpy.utils.previews.remove(_pcoll)
    _pcoll = None


def first_picture(h: dict) -> Path | None:
    """The first frame (or depth map, coloured) of an image handle."""
    from .nodes.viewer import item_path, items

    for _label, kind, payload, *_rest in items(h)[:1]:
        if kind in ("file", "depth"):
            p = item_path(kind, payload)
            return p if p is not None and Path(p).is_file() else None
    return None


def icon_for(h: dict) -> int:
    """Preview icon id of the handle's first picture, 0 when there is none (yet)."""
    if _pcoll is None or not h.get("ready") or h.get("type") not in IMAGE_TYPES:
        return 0
    try:
        p = first_picture(h)
    except (OSError, ValueError):
        return 0
    if p is None:
        return 0
    key = str(p)
    prev = _pcoll.get(key) or _pcoll.load(key, key, "IMAGE")
    return prev.icon_id


def draw(node, layout, outputs: dict) -> None:
    for s in node.outputs:
        h = outputs.get(s.identifier)
        if s.enabled and isinstance(h, dict) and h.get("type") in IMAGE_TYPES:
            icon = icon_for(h)
            if icon:  # foldable; open state in the node's show_thumbnail
                from .nodes.base import fold

                body = fold(layout, node, "show_thumbnail")
                if body is not None:
                    body.template_icon(icon_value=icon, scale=8.0)
            return
