"""Value and math utility nodes (shader-editor style): Value, Integer, Boolean, Math, Clamp, Map Range,
Compare, Boolean Math, Switch, Float to Integer.

They compute in Blender on every change (no bake). Their outputs are value handles that any parameter
socket accepts; a parameter's resolved value is part of its node's hash, so driving a setting through these
nodes bakes exactly like typing the same number.
"""

from __future__ import annotations

import math

import bpy

from .. import engine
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

    def compute(self, inputs, values):
        return {"value": dict(type=self.out_kind, value=self.evaluate(values))}, {}

    def evaluate(self, values):
        raise NotImplementedError

    def set_enabled(self, visible: set):
        for s in self.inputs:
            want = s.identifier in visible
            if s.enabled != want:
                s.enabled = want


def _out(kind, label="Value"):
    return (("value", label, kind),)


class SplattingValueNode(UtilityNode, bpy.types.Node):
    """A number"""

    bl_idname, bl_label, bl_icon = "SplattingValueNode", "Value", "NONE"
    node_type = "value"
    hashed_props = ("value",)
    outputs_def = _out("float")
    value: bpy.props.FloatProperty(name="Value", default=0.5, update=on_change)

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
    value: bpy.props.IntProperty(name="Integer", default=1, update=on_change)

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
    value: bpy.props.BoolProperty(name="Boolean", default=False, update=on_change)

    def draw_settings(self, context, layout):
        layout.prop(self, "value", text="Boolean")

    def evaluate(self, values):
        return bool(self.value)


# (identifier, label, description, number of inputs, function)
MATH_OPS = [
    ("ADD", "Add", "A + B", 2, lambda a, b, c: a + b),
    ("SUBTRACT", "Subtract", "A − B", 2, lambda a, b, c: a - b),
    ("MULTIPLY", "Multiply", "A × B", 2, lambda a, b, c: a * b),
    ("DIVIDE", "Divide", "A ÷ B", 2, lambda a, b, c: a / b),
    ("MULTIPLY_ADD", "Multiply Add", "A × B + C", 3, lambda a, b, c: a * b + c),
    ("POWER", "Power", "A to the power B", 2, lambda a, b, c: a ** b),
    ("LOGARITHM", "Logarithm", "Logarithm of A to base B", 2, lambda a, b, c: math.log(a, b)),
    ("SQRT", "Square Root", "√A", 1, lambda a, b, c: math.sqrt(a)),
    ("ABSOLUTE", "Absolute", "|A|", 1, lambda a, b, c: abs(a)),
    ("MINIMUM", "Minimum", "The smaller of A and B", 2, lambda a, b, c: min(a, b)),
    ("MAXIMUM", "Maximum", "The larger of A and B", 2, lambda a, b, c: max(a, b)),
    ("SIGN", "Sign", "−1, 0 or 1", 1, lambda a, b, c: float((a > 0) - (a < 0))),
    ("ROUND", "Round", "A rounded to the nearest integer", 1, lambda a, b, c: float(math.floor(a + 0.5))),
    ("FLOOR", "Floor", "The largest integer ≤ A", 1, lambda a, b, c: float(math.floor(a))),
    ("CEIL", "Ceil", "The smallest integer ≥ A", 1, lambda a, b, c: float(math.ceil(a))),
    ("TRUNCATE", "Truncate", "A without its fraction", 1, lambda a, b, c: float(math.trunc(a))),
    ("FRACTION", "Fraction", "A − floor(A)", 1, lambda a, b, c: a - math.floor(a)),
    ("MODULO", "Modulo", "Remainder of A ÷ B (floored)", 2, lambda a, b, c: a - b * math.floor(a / b)),
    ("SNAP", "Snap", "A rounded down to a multiple of B", 2, lambda a, b, c: math.floor(a / b) * b),
]
_MATH = {o[0]: o for o in MATH_OPS}


def _update_math(self, context):
    self.update_sockets()
    on_change(self, context)


class SplattingMathNode(UtilityNode, bpy.types.Node):
    """Math on numbers"""

    bl_idname, bl_label = "SplattingMathNode", "Math"
    node_type = "math"
    hashed_props = ("operation", "use_clamp")
    params_def = (("a", "A", "float", dict(default=0.5)), ("b", "B", "float", dict(default=0.5)),
                  ("c", "C", "float", dict(default=0.0)))
    outputs_def = _out("float")
    operation: bpy.props.EnumProperty(name="Operation", default="ADD", update=_update_math,
                                      items=[(o[0], o[1], o[2]) for o in MATH_OPS])
    use_clamp: bpy.props.BoolProperty(name="Clamp", default=False, update=on_change,
                                      description="Clamp the result to 0..1")

    def init(self, context):
        super().init(context)
        self.update_sockets()

    def update_sockets(self):
        self.set_enabled({"a", "b", "c"}.intersection(["a", "b", "c"][: _MATH[self.operation][3]]))

    def draw_label(self):
        return _MATH[self.operation][1]

    def draw_settings(self, context, layout):
        layout.prop(self, "operation", text="")
        layout.prop(self, "use_clamp")

    def hashed_settings(self, values):
        n = _MATH[self.operation][3]
        used = {k: v for k, v in values.items() if k in ["a", "b", "c"][:n]}
        return {"operation": self.operation, "use_clamp": self.use_clamp, **used}

    def evaluate(self, values):
        try:
            v = float(_MATH[self.operation][4](values["a"], values["b"], values["c"]))
        except (ZeroDivisionError, ValueError, OverflowError) as e:
            raise NodeError(f"{_MATH[self.operation][1]}: {e}") from e
        if not math.isfinite(v):
            raise NodeError(f"{_MATH[self.operation][1]}: result is not finite")
        return min(max(v, 0.0), 1.0) if self.use_clamp else v


class SplattingClampNode(UtilityNode, bpy.types.Node):
    """Keep a number between Min and Max"""

    bl_idname, bl_label = "SplattingClampNode", "Clamp"
    node_type = "clamp"
    hashed_props = ("clamp_type",)
    params_def = (("value", "Value", "float", dict(default=1.0)), ("min", "Min", "float", dict(default=0.0)),
                  ("max", "Max", "float", dict(default=1.0)))
    outputs_def = _out("float", "Result")
    clamp_type: bpy.props.EnumProperty(
        name="Clamp Type", default="MINMAX", update=on_change,
        items=[("MINMAX", "Min Max", "Clamp between Min and Max"),
               ("RANGE", "Range", "Clamp between Min and Max, swapped when Min > Max")])

    def draw_settings(self, context, layout):
        layout.prop(self, "clamp_type", text="")

    def evaluate(self, values):
        lo, hi = values["min"], values["max"]
        if self.clamp_type == "RANGE" and lo > hi:
            lo, hi = hi, lo
        return min(max(values["value"], lo), hi)


class SplattingMapRangeNode(UtilityNode, bpy.types.Node):
    """Remap a number from one range to another"""

    bl_idname, bl_label = "SplattingMapRangeNode", "Map Range"
    node_type = "map_range"
    hashed_props = ("interpolation", "use_clamp")
    params_def = (("value", "Value", "float", dict(default=1.0)),
                  ("from_min", "From Min", "float", dict(default=0.0)),
                  ("from_max", "From Max", "float", dict(default=1.0)),
                  ("to_min", "To Min", "float", dict(default=0.0)),
                  ("to_max", "To Max", "float", dict(default=1.0)),
                  ("steps", "Steps", "float", dict(default=4.0, min=0.0)))
    outputs_def = _out("float", "Result")
    interpolation: bpy.props.EnumProperty(
        name="Interpolation", default="LINEAR", update=_update_math,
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
        span = v["from_max"] - v["from_min"]
        f = (v["value"] - v["from_min"]) / span if span else 0.0
        if self.interpolation == "STEPPED":
            f = math.floor(f * v["steps"]) / v["steps"] if v["steps"] > 0 else 0.0
        elif self.interpolation == "SMOOTHSTEP":
            f = min(max(f, 0.0), 1.0)
            f = f * f * (3.0 - 2.0 * f)
        if self.use_clamp:
            f = min(max(f, 0.0), 1.0)
        return v["to_min"] + f * (v["to_max"] - v["to_min"])


COMPARE_OPS = [("LESS_THAN", "Less Than", "A < B"), ("LESS_EQUAL", "Less Than or Equal", "A ≤ B"),
               ("GREATER_THAN", "Greater Than", "A > B"), ("GREATER_EQUAL", "Greater Than or Equal", "A ≥ B"),
               ("EQUAL", "Equal", "|A − B| ≤ Epsilon"), ("NOT_EQUAL", "Not Equal", "|A − B| > Epsilon")]


class SplattingCompareNode(UtilityNode, bpy.types.Node):
    """Compare two numbers"""

    bl_idname, bl_label = "SplattingCompareNode", "Compare"
    node_type = "compare"
    out_kind = "bool"
    hashed_props = ("operation",)
    params_def = (("a", "A", "float", dict(default=0.0)), ("b", "B", "float", dict(default=0.0)),
                  ("epsilon", "Epsilon", "float", dict(default=0.001, min=0.0)))
    outputs_def = _out("bool", "Result")
    operation: bpy.props.EnumProperty(name="Operation", default="GREATER_THAN", update=_update_math,
                                      items=COMPARE_OPS)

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
        a, b, eps = v["a"], v["b"], v["epsilon"]
        return {"LESS_THAN": a < b, "LESS_EQUAL": a <= b, "GREATER_THAN": a > b, "GREATER_EQUAL": a >= b,
                "EQUAL": abs(a - b) <= eps, "NOT_EQUAL": abs(a - b) > eps}[self.operation]


BOOL_OPS = [("AND", "And", "A and B"), ("OR", "Or", "A or B"), ("NOT", "Not", "Not A"),
            ("NAND", "Not And", "Not (A and B)"), ("NOR", "Nor", "Not (A or B)"),
            ("XOR", "Exclusive Or", "A or B, not both"), ("XNOR", "Equal", "A equals B")]


class SplattingBooleanMathNode(UtilityNode, bpy.types.Node):
    """Logic on booleans"""

    bl_idname, bl_label = "SplattingBooleanMathNode", "Boolean Math"
    node_type = "boolean_math"
    out_kind = "bool"
    hashed_props = ("operation",)
    params_def = (("a", "A", "bool", dict(default=False)), ("b", "B", "bool", dict(default=False)))
    outputs_def = _out("bool", "Boolean")
    operation: bpy.props.EnumProperty(name="Operation", default="AND", update=_update_math, items=BOOL_OPS)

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
        a, b = v["a"], v["b"]
        return {"AND": a and b, "OR": a or b, "NOT": not a, "NAND": not (a and b), "NOR": not (a or b),
                "XOR": a != b, "XNOR": a == b}[self.operation]


class SplattingSwitchNode(UtilityNode, bpy.types.Node):
    """Pick one of two numbers"""

    bl_idname, bl_label = "SplattingSwitchNode", "Switch"
    node_type = "switch"
    params_def = (("switch", "Switch", "bool", dict(default=False)), ("false", "False", "float", dict(default=0.0)),
                  ("true", "True", "float", dict(default=1.0)))
    outputs_def = _out("float", "Output")

    def evaluate(self, v):
        return v["true"] if v["switch"] else v["false"]


class SplattingFloatToIntNode(UtilityNode, bpy.types.Node):
    """Convert a number to a whole number"""

    bl_idname, bl_label = "SplattingFloatToIntNode", "Float to Integer"
    node_type = "float_to_int"
    out_kind = "int"
    hashed_props = ("rounding_mode",)
    params_def = (("float", "Float", "float", dict(default=0.0)),)
    outputs_def = _out("int", "Integer")
    rounding_mode: bpy.props.EnumProperty(
        name="Rounding Mode", default="ROUND", update=on_change,
        items=[("ROUND", "Round", "Nearest integer"), ("FLOOR", "Floor", "Round down"),
               ("CEILING", "Ceiling", "Round up"), ("TRUNCATE", "Truncate", "Round toward zero")])

    def draw_settings(self, context, layout):
        layout.prop(self, "rounding_mode", text="")

    def evaluate(self, v):
        x = v["float"]
        return int({"ROUND": math.floor(x + 0.5), "FLOOR": math.floor(x), "CEILING": math.ceil(x),
                    "TRUNCATE": math.trunc(x)}[self.rounding_mode])


CLASSES = [SplattingValueNode, SplattingIntegerNode, SplattingBooleanNode, SplattingMathNode, SplattingClampNode,
           SplattingMapRangeNode, SplattingCompareNode, SplattingBooleanMathNode, SplattingSwitchNode,
           SplattingFloatToIntNode]
