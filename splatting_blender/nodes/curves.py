"""Float Curve: a number (or every element of an Array) mapped through a curve drawn with Blender's own editor.

A Python node can't own a CurveMapping (bpy.props has no such property), so each Float Curve node keeps a small
hidden shader node tree (".Splatting Curve") with one shader Float Curve node in it and draws that node's curve
widget. The tree is referenced by a pointer property, so it is saved with the node, copied with it and appended
with it. Curve edits don't call our update callbacks: the add-on's timer compares each curve's points every tick
(`poll_curves`) and marks the tree changed when they moved. The curve is part of the node's hash, as its points.

Evaluation samples the curve into a table (as Blender itself evaluates curves) and interpolates with numpy, so
an Array of a million values maps instantly. Outside the curve's points the Extend mode of the widget applies
(Extend Horizontal: the end values; Extend Extrapolated: the end slopes).
"""

from __future__ import annotations

import bpy
import numpy as np

from ..engine import NodeError
from .utility import UtilityNode, _arr, _out

HELPER_TREE = ".Splatting Curve"
TABLE = 1025
_signatures: dict[int, tuple] = {}
_tables: dict[int, tuple] = {}  # node → its sampled curve, for evaluate() during one compute()
ANY = [False]  # a Float Curve exists: the timer ticks faster so curve edits show quickly


def _helper(node) -> bpy.types.Node | None:
    tree = node.curve_tree
    if tree is None:
        return None
    return next((n for n in tree.nodes if n.bl_idname == "ShaderNodeFloatCurve"), None)


def _new_helper_tree():
    tree = bpy.data.node_groups.new(HELPER_TREE, "ShaderNodeTree")
    tree.nodes.new("ShaderNodeFloatCurve")
    return tree


def curve_signature(mapping) -> tuple:
    """What the curve's result depends on: its points (position, handle type) and the extend mode."""
    c = mapping.curves[0]
    return (mapping.extend, tuple((round(p.location[0], 6), round(p.location[1], 6), p.handle_type)
                                  for p in c.points))


def curve_table(mapping) -> tuple[np.ndarray, np.ndarray, bool]:
    """(x, y, extrapolate): the curve sampled between its first and last point."""
    mapping.initialize()
    c = mapping.curves[0]
    xs_pts = [p.location[0] for p in c.points]
    lo, hi = min(xs_pts), max(xs_pts)
    if hi - lo < 1e-9:
        hi = lo + 1e-9
    xs = np.linspace(lo, hi, TABLE)
    ys = np.array([mapping.evaluate(c, float(x)) for x in xs])
    return xs, ys, mapping.extend == "EXTRAPOLATED"


def apply_table(v, xs: np.ndarray, ys: np.ndarray, extrapolate: bool):
    """The curve at v (a number or a numpy array)."""
    a = np.asarray(v, np.float64)
    out = np.interp(a, xs, ys)
    if extrapolate:
        s0 = (ys[1] - ys[0]) / (xs[1] - xs[0])
        s1 = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        out = np.where(a < xs[0], ys[0] + (a - xs[0]) * s0, out)
        out = np.where(a > xs[-1], ys[-1] + (a - xs[-1]) * s1, out)
    return out


class SplattingFloatCurveNode(UtilityNode, bpy.types.Node):
    """Map a number (or every element of an Array) through a curve, drawn with Blender's curve editor"""

    bl_idname, bl_label = "SplattingFloatCurveNode", "Float Curve"
    bl_width_default = 240
    node_type = "float_curve"
    params_def = (("factor", "Factor", "float",
                   _arr(1.0, "How much of the curve to apply: 0 = Value unchanged, 1 = the curve's result",
                        min=0.0, max=1.0, subtype="FACTOR")),
                  ("value", "Value", "float", _arr(1.0, "The number or Array to map")))
    outputs_def = _out("float", array=True)
    output_tips = {"value": "The mapped value: an Array when any input is one"}

    curve_tree: bpy.props.PointerProperty(type=bpy.types.NodeTree, name="Curve",
                                          description="The hidden node tree holding this node's curve")

    def init(self, context):
        super().init(context)
        self.curve_tree = _new_helper_tree()

    def copy(self, node):
        super().copy(node)
        self.curve_tree = node.curve_tree.copy() if node.curve_tree is not None else _new_helper_tree()

    def free(self):
        tree = self.curve_tree
        super().free()
        self.curve_tree = None
        if tree is not None and tree.users == 0:
            bpy.data.node_groups.remove(tree)

    def draw_settings(self, context, layout):
        h = _helper(self)
        if h is None:
            layout.label(text="the curve is missing: add the node again", icon="ERROR")
            return
        layout.template_curve_mapping(h, "mapping")

    def hashed_settings(self, values):
        h = _helper(self)
        return {**values, "curve": curve_signature(h.mapping) if h else None}

    def compute(self, inputs, values):
        h = _helper(self)
        if h is None:
            raise NodeError("the curve is missing: add the node again")
        key = self.as_pointer()
        _tables[key] = curve_table(h.mapping)
        try:
            return super().compute(inputs, values)
        finally:
            _tables.pop(key, None)

    def evaluate(self, v):
        xs, ys, extra = _tables[self.as_pointer()]
        value, f = v["value"], v["factor"]
        return np.asarray(value, np.float64) * (1 - np.asarray(f)) + apply_table(value, xs, ys, extra) * f


def poll_curves() -> bool:
    """Timer: True when a Float Curve's points changed since the last tick (the curve editor gives no update)."""
    from .. import engine

    changed, seen, any_curve = False, set(), False
    for tree in engine.splatting_trees():
        for n in tree.nodes:
            if n.bl_idname != SplattingFloatCurveNode.bl_idname:
                continue
            any_curve = True
            h = _helper(n)
            if h is None:
                continue
            key = n.as_pointer()
            seen.add(key)
            sig = curve_signature(h.mapping)
            if _signatures.get(key) != sig:
                changed = changed or key in _signatures
                _signatures[key] = sig
    for key in set(_signatures) - seen:
        del _signatures[key]
    ANY[0] = any_curve
    return changed


CLASSES = [SplattingFloatCurveNode]
