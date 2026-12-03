"""Vector nodes (shader-editor style): Combine XYZ, Separate XYZ, Vector Math.

A vector is three numbers (a position, a direction, or a colour as r, g, b). Like the math nodes they work on
single values or per element on Arrays: a vector Array holds one vector per element (n × 3, dtype "vector"),
numbers and number Arrays broadcast to all three components, and every Array must belong to the same data.
"""

from __future__ import annotations

import bpy
import numpy as np

from ..core import arrays
from ..engine import NodeError
from .base import on_change
from .utility import UtilityNode, _arr


def per_group(args: list) -> tuple[dict | None, list[list]]:
    """(template Array, per group: the arguments as numpy values) for vector maths. Numbers and number Arrays
    become columns (n × 1) so they broadcast over vectors; single vectors are (3,). No Array linked: one
    "group" of plain values, template None."""
    hs = [a for a in args if arrays.is_array(a)]
    as_np = lambda a: np.asarray(a, np.float64)  # noqa: E731
    if not hs:
        return None, [[as_np(a) for a in args]]
    try:
        tpl = arrays.same_domain(hs)
        loaded = [arrays.load(a) if arrays.is_array(a) else None for a in args]
    except arrays.ArrayError as e:
        raise NodeError(str(e)) from e
    groups = []
    for i in range(len(tpl["groups"])):
        row = []
        for a, ld in zip(args, loaded):
            if ld is None:
                row.append(as_np(a))
            else:
                v = ld[i].astype(np.float64)
                row.append(v if v.ndim == 2 else v[:, None])
        groups.append(row)
    return tpl, groups


def output(tpl: dict | None, results: list, kind: str) -> dict:
    """A value handle (no Array linked) or an Array on the template's data. `kind` "vector" or "float"."""
    bad = sum(int((~np.isfinite(r)).sum()) for r in results)
    if bad:
        raise NodeError(f"{bad} results are not finite numbers (division by zero, …)")
    if tpl is None:
        r = results[0]
        return dict(type=kind, value=[float(x) for x in np.broadcast_to(r, (3,))] if kind == "vector" else float(r))
    n = [g["n"] for g in tpl["groups"]]
    shape = (lambda k: (k, 3)) if kind == "vector" else (lambda k: (k,))
    vals = [np.ascontiguousarray(np.broadcast_to(np.reshape(r, (-1, 3) if kind == "vector" else (-1,))
                                                 if np.ndim(r) else r, shape(k))) for r, k in zip(results, n)]
    return arrays.make(tpl["domain"], tpl["groups"], vals)


def _status(self, context, layout, full):
    from .. import engine

    r = engine.result(self)
    if r.error:
        layout.label(text=r.error, icon="ERROR")
        return
    shown = {s.identifier for s in self.outputs if s.enabled}
    for sid, out in r.outputs.items():
        if sid not in shown:
            continue
        if "value" in out:
            v = out["value"]
            text = f"({v[0]:.4g}, {v[1]:.4g}, {v[2]:.4g})" if isinstance(v, list) else f"{v:.6g}"
            layout.label(text=f"= {text}")
        elif arrays.is_array(out) and out.get("ready"):
            layout.label(text=f"= {arrays.describe(out)}")


class SplattingCombineXYZNode(UtilityNode, bpy.types.Node):
    """Make a vector (or a vector per element) from three numbers or Arrays. For a colour: X = red, Y = green,
    Z = blue, each 0..1"""

    bl_idname, bl_label = "SplattingCombineXYZNode", "Combine XYZ"
    node_type = "combine_xyz"
    params_def = (("x", "X", "float", _arr(0.0, "X (or red): a number or an Array")),
                  ("y", "Y", "float", _arr(0.0, "Y (or green): a number or an Array")),
                  ("z", "Z", "float", _arr(0.0, "Z (or blue): a number or an Array")))
    outputs_def = (("vector", "Vector", "vector", True),)
    output_tips = {"vector": "The vector: a vector Array when any input is an Array"}
    draw_status = _status

    def compute(self, inputs, values):
        tpl, groups = per_group([values["x"], values["y"], values["z"]])
        res = []
        for x, y, z in groups:
            n = max(np.shape(x)[0] if np.ndim(x) else 1, np.shape(y)[0] if np.ndim(y) else 1,
                    np.shape(z)[0] if np.ndim(z) else 1)
            cols = [np.broadcast_to(np.reshape(c, (-1,)) if np.ndim(c) else c, (n,)) for c in (x, y, z)]
            res.append(np.stack(cols, axis=-1) if tpl else np.array([float(x), float(y), float(z)]))
        return {"vector": output(tpl, res, "vector")}, {}


class SplattingSeparateXYZNode(UtilityNode, bpy.types.Node):
    """Split a vector (or a vector Array) into its X, Y and Z (red, green, blue for a colour)"""

    bl_idname, bl_label = "SplattingSeparateXYZNode", "Separate XYZ"
    node_type = "separate_xyz"
    params_def = (("vector", "Vector", "vector", _arr((0.0, 0.0, 0.0), "A vector or a vector Array")),)
    outputs_def = (("x", "X", "float", True), ("y", "Y", "float", True), ("z", "Z", "float", True))
    output_tips = {"x": "X (red)", "y": "Y (green)", "z": "Z (blue)"}
    draw_status = _status

    def compute(self, inputs, values):
        tpl, groups = per_group([values["vector"]])
        outs = {}
        for i, sid in enumerate("xyz"):
            comp = [np.broadcast_to(v, (3,))[i] if v.ndim == 1 else v[:, i if v.shape[1] == 3 else 0] for (v,) in groups]
            outs[sid] = output(tpl, comp, "float")
        return outs, {}


# (identifier, name, description, inputs used, output: "vector" or "value", numpy function of a, b, c, scale)
def _len(v):
    return np.linalg.norm(np.broadcast_to(v, np.broadcast_shapes(np.shape(v), (3,))), axis=-1)


VECTOR_OPS = [
    ("ADD", "Add", "A + B", "ab", "vector", lambda a, b, c, s: a + b),
    ("SUBTRACT", "Subtract", "A − B", "ab", "vector", lambda a, b, c, s: a - b),
    ("MULTIPLY", "Multiply", "A × B, component by component", "ab", "vector", lambda a, b, c, s: a * b),
    ("DIVIDE", "Divide", "A ÷ B, component by component", "ab", "vector", lambda a, b, c, s: np.divide(a, b)),
    ("MULTIPLY_ADD", "Multiply Add", "A × B + C", "abc", "vector", lambda a, b, c, s: a * b + c),
    ("CROSS_PRODUCT", "Cross Product", "A × B (perpendicular to both)", "ab", "vector",
     lambda a, b, c, s: np.cross(np.broadcast_to(a, np.broadcast_shapes(np.shape(a), np.shape(b), (3,))),
                                 np.broadcast_to(b, np.broadcast_shapes(np.shape(a), np.shape(b), (3,))))),
    ("PROJECT", "Project", "A projected onto B", "ab", "vector",
     lambda a, b, c, s: (np.sum(a * b, axis=-1) / np.sum(b * b, axis=-1))[..., None] * b),
    ("REFLECT", "Reflect", "A reflected at the plane with normal B", "ab", "vector",
     lambda a, b, c, s: a - 2 * np.sum(a * (n := b / _len(b)[..., None]), axis=-1)[..., None] * n),
    ("DOT_PRODUCT", "Dot Product", "A · B", "ab", "value", lambda a, b, c, s: np.sum(a * b, axis=-1)),
    ("DISTANCE", "Distance", "Distance between A and B", "ab", "value", lambda a, b, c, s: _len(a - b)),
    ("LENGTH", "Length", "Length of A", "a", "value", lambda a, b, c, s: _len(a)),
    ("SCALE", "Scale", "A × Scale", "as", "vector", lambda a, b, c, s: a * s),
    ("NORMALIZE", "Normalize", "A scaled to length 1", "a", "vector", lambda a, b, c, s: a / _len(a)[..., None]),
    ("ABSOLUTE", "Absolute", "|A| per component", "a", "vector", lambda a, b, c, s: np.abs(a)),
    ("MINIMUM", "Minimum", "The smaller of A and B per component", "ab", "vector", lambda a, b, c, s: np.minimum(a, b)),
    ("MAXIMUM", "Maximum", "The larger of A and B per component", "ab", "vector", lambda a, b, c, s: np.maximum(a, b)),
    ("FLOOR", "Floor", "Round each component down", "a", "vector", lambda a, b, c, s: np.floor(a)),
    ("CEIL", "Ceil", "Round each component up", "a", "vector", lambda a, b, c, s: np.ceil(a)),
    ("FRACTION", "Fraction", "A − floor(A) per component", "a", "vector", lambda a, b, c, s: a - np.floor(a)),
    ("MODULO", "Modulo", "Remainder of A ÷ B per component (floored)", "ab", "vector",
     lambda a, b, c, s: a - b * np.floor(np.divide(a, b))),
    ("SNAP", "Snap", "A rounded down to a multiple of B per component", "ab", "vector",
     lambda a, b, c, s: np.floor(np.divide(a, b)) * b),
    ("WRAP", "Wrap", "A wrapped into the range B..C per component", "abc", "vector",
     lambda a, b, c, s: b + (a - b) - (c - b) * np.floor(np.divide(a - b, c - b))),
]
_VMATH = {o[0]: o for o in VECTOR_OPS}


def _update_vector_math(self, context):
    self.update_sockets()
    on_change(self, context)


class SplattingVectorMathNode(UtilityNode, bpy.types.Node):
    """Math on vectors, or per element on vector Arrays (numbers broadcast to all three components)"""

    bl_idname, bl_label = "SplattingVectorMathNode", "Vector Math"
    node_type = "vector_math"
    hashed_props = ("operation",)
    params_def = (("a", "A", "vector", _arr((0.0, 0.0, 0.0), "First vector (or a vector Array)")),
                  ("b", "B", "vector", _arr((0.0, 0.0, 0.0), "Second vector (or a vector Array)")),
                  ("c", "C", "vector", _arr((0.0, 0.0, 0.0), "Third vector (Multiply Add, Wrap)")),
                  ("scale", "Scale", "float", _arr(1.0, "Scale factor (a number or an Array)")))
    outputs_def = (("vector", "Vector", "vector", True), ("value", "Value", "float", True))
    output_tips = {"vector": "The vector result: a vector Array when any input is an Array",
                   "value": "The number result (Dot Product, Distance, Length)"}
    operation: bpy.props.EnumProperty(name="Operation", default="ADD", update=_update_vector_math,
                                      items=[(o[0], o[1], o[2]) for o in VECTOR_OPS],
                                      description="What to compute")
    draw_status = _status

    def init(self, context):
        super().init(context)
        self.update_sockets()

    def update_sockets(self):
        op = _VMATH[self.operation]
        self.set_enabled({{"a": "a", "b": "b", "c": "c", "s": "scale"}[k] for k in op[3]})
        for s in self.outputs:
            want = s.identifier == op[4]
            if s.enabled != want:
                s.enabled = want

    def draw_label(self):
        return _VMATH[self.operation][1]

    def draw_settings(self, context, layout):
        layout.prop(self, "operation", text="")

    def compute(self, inputs, values):
        op = _VMATH[self.operation]
        ids = ["a", "b", "c", "scale"]
        args = [values.get(k, 0.0) for k in ids]
        tpl, groups = per_group(args)
        with np.errstate(all="ignore"):
            res = []
            for a, b, c, s in groups:
                if np.ndim(s) == 2:  # a number Array as scale: one factor per element
                    s = s[:, :1]
                res.append(np.asarray(op[5](a, b, c, s), np.float64))
        kind = "vector" if op[4] == "vector" else "float"
        out = output(tpl, res, kind)
        other = "value" if op[4] == "vector" else "vector"
        return {op[4]: out, other: dict(type="float" if other == "value" else "vector",
                                         value=0.0 if other == "value" else [0.0, 0.0, 0.0])}, {}


CLASSES = [SplattingCombineXYZNode, SplattingSeparateXYZNode, SplattingVectorMathNode]
