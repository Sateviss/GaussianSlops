"""Multiple-choice dropdowns on nodes: a button that opens a checkbox list of what the linked data has (the
captures of Cameras, the triangulated marker ids). The picks stay in the node's text property (comma-separated),
so saved trees and bake hashes keep working, and a pick the data no longer has still shows (the node reports it).

A node offers one with `choice_items(prop) -> list[(value, label)]` (raise NodeError when there's nothing to list
yet) and draws it with `draw_choices(layout, node, prop, noun)`."""

from __future__ import annotations

import bpy

from ..engine import NodeError


def picked(text: str, prop: str = "") -> list[str]:
    """The picks in a choice text; marker ids may also be space-separated ("3 7")."""
    if prop == "marker_ids":
        text = text.replace(" ", ",")
    return [t.strip() for t in text.split(",") if t.strip()]


def summary(text: str, noun: str, prop: str = "") -> str:
    p = picked(text, prop)
    if not p:
        return f"All {noun}"
    short = ", ".join(v.rsplit("/", 1)[-1] for v in p)  # captures: the folder name is enough on the button
    return short if len(short) <= 28 else f"{len(p)} {noun}"


def draw_choices(layout, node, prop: str, noun: str):
    """The dropdown button for `node.<prop>`, labelled with the picks ("All <noun>" when none)."""
    row = layout.row(align=True)
    row.context_pointer_set("splatting_node", node)
    row.popover(panel=f"SPLATTING_PT_choose_{prop}", text=summary(getattr(node, prop), noun, prop))


class SPLATTING_OT_toggle_choice(bpy.types.Operator):
    """Use or stop using this one (none ticked: all)"""

    bl_idname = "splatting.toggle_choice"
    bl_label = "Toggle"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    tree: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    prop: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    value: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # empty: clear (all)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree)
        node = tree.nodes.get(self.node) if tree else None
        if node is None:
            return {"CANCELLED"}
        cur = picked(getattr(node, self.prop), self.prop)
        if not self.value:
            cur = []
        elif self.value in cur:
            cur.remove(self.value)
        else:
            try:
                order = [v for v, _label in node.choice_items(self.prop)]
            except NodeError:
                order = []
            cur.append(self.value)
            cur.sort(key=lambda v: order.index(v) if v in order else len(order))
        setattr(node, self.prop, ", ".join(cur))
        return {"FINISHED"}


def _panel(prop: str, title: str):
    def draw(self, context):
        node = getattr(context, "splatting_node", None)
        layout = self.layout
        if node is None:
            return
        layout.label(text=title)
        cur = picked(getattr(node, prop), prop)
        try:
            items = node.choice_items(prop)
        except NodeError as e:
            items = []
            layout.label(text=str(e), icon="INFO")
        values = [v for v, _label in items]
        items += [(v, f"{v} (not in the input)") for v in cur if v not in values]
        col = layout.column(align=True)
        op = col.operator("splatting.toggle_choice", text="All", icon="CHECKBOX_HLT" if not cur else "CHECKBOX_DEHLT",
                          emboss=False)
        op.tree, op.node, op.prop, op.value = node.id_data.name, node.name, prop, ""
        for v, label in items:
            op = col.operator("splatting.toggle_choice", text=label, emboss=False,
                              icon="CHECKBOX_HLT" if v in cur else "CHECKBOX_DEHLT")
            op.tree, op.node, op.prop, op.value = node.id_data.name, node.name, prop, v

    return type(f"SPLATTING_PT_choose_{prop}", (bpy.types.Panel,),
                dict(bl_idname=f"SPLATTING_PT_choose_{prop}", bl_label=title, bl_space_type="NODE_EDITOR",
                     bl_region_type="HEADER", bl_ui_units_x=14, draw=draw))


CLASSES = [SPLATTING_OT_toggle_choice, _panel("captures", "Captures"), _panel("marker_ids", "Markers")]
