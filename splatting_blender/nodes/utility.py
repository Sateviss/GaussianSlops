"""Value and math utility nodes (shader-editor style): Value, Integer, Boolean, Math, Clamp, Map Range,
Compare, Boolean Math, Switch, Float to Integer.

They compute in Blender on every change (no bake). Their outputs are value handles that any parameter
socket accepts; a parameter's resolved value is part of its node's hash, so driving a setting through these
nodes bakes exactly like typing the same number.

The math nodes also work per element on Arrays (diamond sockets, like Geometry Nodes fields): with an Array
linked to any input the output is an Array on the same data, numbers broadcast over it, and two Arrays must
belong to the same data (core/arrays.py).
"""

from __future__ import annotations

import bpy
import numpy as np

from .. import engine
from ..core import arrays
from ..core.frames import rolling
from ..engine import NodeError
from .base import SplattingNode, on_change


class UtilityNode(SplattingNode):
    kind = "LAZY"
    bl_width_default = 160
    out_kind = "float"

    def draw_status(self, context, layout, full):
        r = engine.result(self)
        if r.error:
            layout.label(text=r.error, icon="ERROR")
            return
        out = next(iter(r.outputs.values()), None)
        if out and "value" in out:
            v = out["value"]
            layout.label(text=f"= {v:.6g}" if isinstance(v, float) else f"= {v}")
        elif out and arrays.is_array(out) and out.get("ready"):
            n = sum(g["n"] for g in out["groups"])
            layout.label(text=f"= Array, {n} values in {len(out['groups'])} group{'s' if len(out['groups']) != 1 else ''}")

    def compute(self, inputs, values):
        ids = [p[0] for p in self.params_def if p[0] in values]
        args = [values[i] for i in ids]
        try:
            res, tpl = arrays.elementwise(lambda *a: self.evaluate(dict(zip(ids, a))), args)
        except arrays.ArrayError as e:
            raise NodeError(str(e)) from e
        except (ZeroDivisionError, ValueError, OverflowError) as e:
            raise NodeError(f"{self.bl_label}: {e}") from e
        if tpl is None:
            v = np.asarray(res).item()
            if isinstance(v, float) and not np.isfinite(v):
                raise NodeError("the result is not a finite number")
            cast = {"float": float, "int": int, "bool": bool}[self.out_kind]
            return {"value": dict(type=self.out_kind, value=cast(v))}, {}
        dt = {"float": np.float64, "int": np.int64, "bool": np.bool_}[self.out_kind]
        bad = sum(int((~np.isfinite(a)).sum()) for a in res if a.dtype.kind == "f")
        if bad:
            raise NodeError(f"{bad} results are not finite numbers (division by zero, log of ≤ 0, …)")
        return {"value": arrays.make(tpl["domain"], tpl["groups"], [np.asarray(a).astype(dt) for a in res])}, {}

    def evaluate(self, values):
        """Plain numbers or numpy arrays (element-wise); numpy functions only."""
        raise NotImplementedError

    def set_enabled(self, visible: set):
        for s in self.inputs:
            want = s.identifier in visible
            if s.enabled != want:
                s.enabled = want


def _out(kind, label="Value", array=False):
    return (("value", label, kind, array),)


def _arr(default, description, **kw):
    """Options of a math input that also takes Arrays."""
    return dict(default=default, description=description, array=True, **kw)


class SplattingValueNode(UtilityNode, bpy.types.Node):
    """A number"""

    bl_idname, bl_label, bl_icon = "SplattingValueNode", "Value", "NONE"
    node_type = "value"
    hashed_props = ("value",)
    outputs_def = _out("float")
    output_tips = {"value": "This number, for any number input"}
    value: bpy.props.FloatProperty(name="Value", default=0.5, update=on_change, description="The number")

    def draw_settings(self, context, layout):
        layout.prop(self, "value", text="")

    def evaluate(self, values):
        return float(self.value)


class SplattingIntegerNode(UtilityNode, bpy.types.Node):
    """A whole number"""

    bl_idname, bl_label = "SplattingIntegerNode", "Integer"
    node_type = "integer"
    out_kind = "int"
    hashed_props = ("value",)
    outputs_def = _out("int", "Integer")
    output_tips = {"value": "This whole number, for any number input"}
    value: bpy.props.IntProperty(name="Integer", default=1, update=on_change, description="The whole number")

    def draw_settings(self, context, layout):
        layout.prop(self, "value", text="")

    def evaluate(self, values):
        return int(self.value)


class SplattingBooleanNode(UtilityNode, bpy.types.Node):
    """True or false"""

    bl_idname, bl_label = "SplattingBooleanNode", "Boolean"
    node_type = "boolean"
    out_kind = "bool"
    hashed_props = ("value",)
    outputs_def = _out("bool", "Boolean")
    output_tips = {"value": "True or false, for any switch input"}
    value: bpy.props.BoolProperty(name="Boolean", default=False, update=on_change, description="True or false")

    def draw_settings(self, context, layout):
        layout.prop(self, "value", text="Boolean")

    def evaluate(self, values):
        return bool(self.value)


# (identifier, label, description, number of inputs, function). numpy functions, so the same code runs on
# numbers and per element on arrays.
MATH_OPS = [
    ("ADD", "Add", "A + B", 2, lambda a, b, c: a + b),
    ("SUBTRACT", "Subtract", "A − B", 2, lambda a, b, c: a - b),
    ("MULTIPLY", "Multiply", "A × B", 2, lambda a, b, c: a * b),
    ("DIVIDE", "Divide", "A ÷ B", 2, lambda a, b, c: np.divide(a, b)),
    ("MULTIPLY_ADD", "Multiply Add", "A × B + C", 3, lambda a, b, c: a * b + c),
    ("POWER", "Power", "A to the power B", 2, lambda a, b, c: np.power(np.asarray(a, float), b)),
    ("LOGARITHM", "Logarithm", "Logarithm of A to base B", 2, lambda a, b, c: np.log(a) / np.log(b)),
    ("SQRT", "Square Root", "√A", 1, lambda a, b, c: np.sqrt(a)),
    ("ABSOLUTE", "Absolute", "|A|", 1, lambda a, b, c: np.abs(a)),
    ("MINIMUM", "Minimum", "The smaller of A and B", 2, lambda a, b, c: np.minimum(a, b)),
    ("MAXIMUM", "Maximum", "The larger of A and B", 2, lambda a, b, c: np.maximum(a, b)),
    ("SIGN", "Sign", "−1, 0 or 1", 1, lambda a, b, c: np.sign(a)),
    ("ROUND", "Round", "A rounded to the nearest integer", 1, lambda a, b, c: np.floor(np.add(a, 0.5))),
    ("FLOOR", "Floor", "The largest integer ≤ A", 1, lambda a, b, c: np.floor(a)),
    ("CEIL", "Ceil", "The smallest integer ≥ A", 1, lambda a, b, c: np.ceil(a)),
    ("TRUNCATE", "Truncate", "A without its fraction", 1, lambda a, b, c: np.trunc(a)),
    ("FRACTION", "Fraction", "A − floor(A)", 1, lambda a, b, c: a - np.floor(a)),
    ("MODULO", "Modulo", "Remainder of A ÷ B (floored)", 2, lambda a, b, c: a - b * np.floor(np.divide(a, b))),
    ("SNAP", "Snap", "A rounded down to a multiple of B", 2, lambda a, b, c: np.floor(np.divide(a, b)) * b),
]
_MATH = {o[0]: o for o in MATH_OPS}


def _update_math(self, context):
    self.update_sockets()
    on_change(self, context)


class SplattingMathNode(UtilityNode, bpy.types.Node):
    """Math on numbers, or per element on Arrays"""

    bl_idname, bl_label = "SplattingMathNode", "Math"
    node_type = "math"
    hashed_props = ("operation", "use_clamp")
    params_def = (("a", "A", "float", _arr(0.5, "First operand (a number or an Array)")),
                  ("b", "B", "float", _arr(0.5, "Second operand (a number or an Array)")),
                  ("c", "C", "float", _arr(0.0, "Third operand (Multiply Add)")))
    outputs_def = _out("float", array=True)
    output_tips = {"value": "The result: an Array when any input is one"}
    operation: bpy.props.EnumProperty(name="Operation", default="ADD", update=_update_math,
                                      items=[(o[0], o[1], o[2]) for o in MATH_OPS],
                                      description="What to compute")
    use_clamp: bpy.props.BoolProperty(name="Clamp", default=False, update=on_change,
                                      description="Clamp the result to 0..1")

    def init(self, context):
        super().init(context)
        self.update_sockets()

    def update_sockets(self):
        self.set_enabled(set(["a", "b", "c"][: _MATH[self.operation][3]]))

    def draw_label(self):
        return _MATH[self.operation][1]

    def draw_settings(self, context, layout):
        layout.prop(self, "operation", text="")
        layout.prop(self, "use_clamp")

    def evaluate(self, v):
        r = _MATH[self.operation][4](v.get("a", 0.0), v.get("b", 0.0), v.get("c", 0.0))
        return np.clip(r, 0.0, 1.0) if self.use_clamp else r


class SplattingClampNode(UtilityNode, bpy.types.Node):
    """Keep a number (or every element of an Array) between Min and Max"""

    bl_idname, bl_label = "SplattingClampNode", "Clamp"
    node_type = "clamp"
    hashed_props = ("clamp_type",)
    params_def = (("value", "Value", "float", _arr(1.0, "The number or Array to clamp")),
                  ("min", "Min", "float", _arr(0.0, "Lower limit")),
                  ("max", "Max", "float", _arr(1.0, "Upper limit")))
    outputs_def = _out("float", "Result", array=True)
    output_tips = {"value": "Value limited to Min..Max"}
    clamp_type: bpy.props.EnumProperty(
        name="Clamp Type", default="MINMAX", update=on_change, description="How Min > Max is handled",
        items=[("MINMAX", "Min Max", "Clamp between Min and Max"),
               ("RANGE", "Range", "Clamp between Min and Max, swapped when Min > Max")])

    def draw_settings(self, context, layout):
        layout.prop(self, "clamp_type", text="")

    def evaluate(self, v):
        lo, hi = v["min"], v["max"]
        if self.clamp_type == "RANGE":
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return np.minimum(np.maximum(v["value"], lo), hi)


class SplattingMapRangeNode(UtilityNode, bpy.types.Node):
    """Remap a number (or every element of an Array) from one range to another"""

    bl_idname, bl_label = "SplattingMapRangeNode", "Map Range"
    node_type = "map_range"
    hashed_props = ("interpolation", "use_clamp")
    params_def = (("value", "Value", "float", _arr(1.0, "The number or Array to remap")),
                  ("from_min", "From Min", "float", _arr(0.0, "Value that maps to To Min")),
                  ("from_max", "From Max", "float", _arr(1.0, "Value that maps to To Max")),
                  ("to_min", "To Min", "float", _arr(0.0, "Result for From Min")),
                  ("to_max", "To Max", "float", _arr(1.0, "Result for From Max")),
                  ("steps", "Steps", "float", _arr(4.0, "Number of steps (Stepped Linear)", min=0.0)))
    outputs_def = _out("float", "Result", array=True)
    output_tips = {"value": "Value moved from the From range to the To range"}
    interpolation: bpy.props.EnumProperty(
        name="Interpolation", default="LINEAR", update=_update_math, description="Shape of the mapping",
        items=[("LINEAR", "Linear", "Linear interpolation"),
               ("STEPPED", "Stepped Linear", "Linear interpolation in Steps steps"),
               ("SMOOTHSTEP", "Smooth Step", "Smooth Hermite interpolation")])
    use_clamp: bpy.props.BoolProperty(name="Clamp", default=True, update=on_change,
                                      description="Keep the result inside the target range")

    def init(self, context):
        super().init(context)
        self.update_sockets()

    def update_sockets(self):
        visible = {"value", "from_min", "from_max", "to_min", "to_max"}
        if self.interpolation == "STEPPED":
            visible.add("steps")
        self.set_enabled(visible)

    def draw_settings(self, context, layout):
        layout.prop(self, "interpolation", text="")
        layout.prop(self, "use_clamp")

    def evaluate(self, v):
        span = np.subtract(v["from_max"], v["from_min"])
        safe = np.where(span == 0, 1.0, span)
        f = np.where(span == 0, 0.0, (v["value"] - v["from_min"]) / safe)
        if self.interpolation == "STEPPED":
            steps = v.get("steps", 4.0)
            f = np.where(np.greater(steps, 0), np.floor(f * steps) / np.where(np.greater(steps, 0), steps, 1.0), 0.0)
        elif self.interpolation == "SMOOTHSTEP":
            f = np.clip(f, 0.0, 1.0)
            f = f * f * (3.0 - 2.0 * f)
        if self.use_clamp:
            f = np.clip(f, 0.0, 1.0)
        return v["to_min"] + f * (np.subtract(v["to_max"], v["to_min"]))


COMPARE_OPS = [("LESS_THAN", "Less Than", "A < B"), ("LESS_EQUAL", "Less Than or Equal", "A ≤ B"),
               ("GREATER_THAN", "Greater Than", "A > B"), ("GREATER_EQUAL", "Greater Than or Equal", "A ≥ B"),
               ("EQUAL", "Equal", "|A − B| ≤ Epsilon"), ("NOT_EQUAL", "Not Equal", "|A − B| > Epsilon")]


class SplattingCompareNode(UtilityNode, bpy.types.Node):
    """Compare two numbers, or Arrays per element"""

    bl_idname, bl_label = "SplattingCompareNode", "Compare"
    node_type = "compare"
    out_kind = "bool"
    hashed_props = ("operation",)
    params_def = (("a", "A", "float", _arr(0.0, "First number or Array")),
                  ("b", "B", "float", _arr(0.0, "Second number or Array")),
                  ("epsilon", "Epsilon", "float", _arr(0.001, "How far apart A and B may be and still count as "
                                                                "equal", min=0.0)))
    outputs_def = _out("bool", "Result", array=True)
    output_tips = {"value": "True where the comparison holds (an Array of true/false when an input is one)"}
    operation: bpy.props.EnumProperty(name="Operation", default="GREATER_THAN", update=_update_math,
                                      items=COMPARE_OPS, description="The comparison")

    def init(self, context):
        super().init(context)
        self.update_sockets()

    def update_sockets(self):
        self.set_enabled({"a", "b", "epsilon"} if self.operation in ("EQUAL", "NOT_EQUAL") else {"a", "b"})

    def draw_label(self):
        return dict((o[0], o[1]) for o in COMPARE_OPS)[self.operation]

    def draw_settings(self, context, layout):
        layout.prop(self, "operation", text="")

    def evaluate(self, v):
        a, b, op = v["a"], v["b"], self.operation
        if op in ("EQUAL", "NOT_EQUAL"):
            close = np.abs(np.subtract(a, b)) <= v.get("epsilon", 0.001)
            return close if op == "EQUAL" else ~close
        return {"LESS_THAN": np.less, "LESS_EQUAL": np.less_equal, "GREATER_THAN": np.greater,
                "GREATER_EQUAL": np.greater_equal}[op](a, b)


BOOL_OPS = [("AND", "And", "A and B"), ("OR", "Or", "A or B"), ("NOT", "Not", "Not A"),
            ("NAND", "Not And", "Not (A and B)"), ("NOR", "Nor", "Not (A or B)"),
            ("XOR", "Exclusive Or", "A or B, not both"), ("XNOR", "Equal", "A equals B")]


class SplattingBooleanMathNode(UtilityNode, bpy.types.Node):
    """Logic on booleans, or boolean Arrays per element"""

    bl_idname, bl_label = "SplattingBooleanMathNode", "Boolean Math"
    node_type = "boolean_math"
    out_kind = "bool"
    hashed_props = ("operation",)
    params_def = (("a", "A", "bool", _arr(False, "First true/false (or boolean Array)")),
                  ("b", "B", "bool", _arr(False, "Second true/false (or boolean Array)")))
    outputs_def = _out("bool", "Boolean", array=True)
    output_tips = {"value": "The logic result"}
    operation: bpy.props.EnumProperty(name="Operation", default="AND", update=_update_math, items=BOOL_OPS,
                                      description="The logic operation")

    def init(self, context):
        super().init(context)
        self.update_sockets()

    def update_sockets(self):
        self.set_enabled({"a"} if self.operation == "NOT" else {"a", "b"})

    def draw_label(self):
        return dict((o[0], o[1]) for o in BOOL_OPS)[self.operation]

    def draw_settings(self, context, layout):
        layout.prop(self, "operation", text="")

    def evaluate(self, v):
        a, b = np.asarray(v["a"], bool), np.asarray(v.get("b", False), bool)
        return {"AND": a & b, "OR": a | b, "NOT": ~a, "NAND": ~(a & b), "NOR": ~(a | b),
                "XOR": a ^ b, "XNOR": ~(a ^ b)}[self.operation]


class SplattingSwitchNode(UtilityNode, bpy.types.Node):
    """Pick one of two numbers (per element with Arrays)"""

    bl_idname, bl_label = "SplattingSwitchNode", "Switch"
    node_type = "switch"
    params_def = (("switch", "Switch", "bool", _arr(False, "Which input to pass on: off = False, on = True")),
                  ("false", "False", "float", _arr(0.0, "Passed on when Switch is off")),
                  ("true", "True", "float", _arr(1.0, "Passed on when Switch is on")))
    outputs_def = _out("float", "Output", array=True)
    output_tips = {"value": "False or True, depending on Switch"}

    def evaluate(self, v):
        return np.where(v["switch"], v["true"], v["false"])


class SplattingFloatToIntNode(UtilityNode, bpy.types.Node):
    """Convert a number (or an Array) to whole numbers"""

    bl_idname, bl_label = "SplattingFloatToIntNode", "Float to Integer"
    node_type = "float_to_int"
    out_kind = "int"
    hashed_props = ("rounding_mode",)
    params_def = (("float", "Float", "float", _arr(0.0, "The number or Array to convert")),)
    outputs_def = _out("int", "Integer", array=True)
    output_tips = {"value": "Float as a whole number"}
    rounding_mode: bpy.props.EnumProperty(
        name="Rounding Mode", default="ROUND", update=on_change, description="How the fraction is dropped",
        items=[("ROUND", "Round", "Nearest integer"), ("FLOOR", "Floor", "Round down"),
               ("CEILING", "Ceiling", "Round up"), ("TRUNCATE", "Truncate", "Round toward zero")])

    def draw_settings(self, context, layout):
        layout.prop(self, "rounding_mode", text="")

    def evaluate(self, v):
        x = v["float"]
        return {"ROUND": np.floor(np.add(x, 0.5)), "FLOOR": np.floor(x), "CEILING": np.ceil(x),
                "TRUNCATE": np.trunc(x)}[self.rounding_mode]


class SplattingRollingNode(UtilityNode, bpy.types.Node):
    """Median, mean, minimum or maximum of each Array value and its neighbours (in element order, per group:
    per video for frame Arrays). E.g. the local median sharpness a blur test compares against"""

    bl_idname, bl_label = "SplattingRollingNode", "Rolling Statistic"
    node_type = "rolling"
    hashed_props = ("operation",)
    inputs_def = (("array", "Array", "array", False),)
    input_tips = {"array": "The values, e.g. Frame Scores' Sharpness"}
    required_inputs = ("array",)
    params_def = (("window", "Window", "int",
                   dict(default=31, min=1, soft_max=121,
                        description="How many neighbouring elements (made odd, centred; the ends repeat the edge "
                                    "value). 31 video frames ≈ 1 s at 30 fps")),)
    outputs_def = (("value", "Array", "array"),)
    output_tips = {"value": "One value per element, on the same data as the input"}
    operation: bpy.props.EnumProperty(
        name="Operation", default="MEDIAN", update=on_change, description="The statistic over the window",
        items=[("MEDIAN", "Median", "Middle value: ignores single outliers"), ("MEAN", "Mean", "Average"),
               ("MIN", "Minimum", "Smallest value"), ("MAX", "Maximum", "Largest value")])

    def draw_label(self):
        return "Rolling " + {"MEDIAN": "Median", "MEAN": "Mean", "MIN": "Minimum", "MAX": "Maximum"}[self.operation]

    def draw_settings(self, context, layout):
        layout.prop(self, "operation", text="")

    def compute(self, inputs, values):
        h = inputs["array"]
        try:
            vals = arrays.load(h)
        except arrays.ArrayError as e:
            raise NodeError(str(e)) from e
        out = [rolling(v, values["window"], self.operation) for v in vals]
        return {"value": arrays.make(h["domain"], h["groups"], out)}, {}


CLASSES = [SplattingValueNode, SplattingIntegerNode, SplattingBooleanNode, SplattingMathNode, SplattingClampNode,
           SplattingMapRangeNode, SplattingCompareNode, SplattingBooleanMathNode, SplattingSwitchNode,
           SplattingFloatToIntNode, SplattingRollingNode]
