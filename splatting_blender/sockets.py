"""Link types (BLENDER_PLAN.md §5). Every link carries a small JSON handle, never the data itself."""

import bpy

# handle "type" → (socket idname suffix, label, colour)
LINK_TYPES = {
    "media": ("Media", "Media", (0.85, 0.55, 0.20, 1.0)),
    "frame_scores": ("FrameScores", "Frame scores", (0.75, 0.75, 0.30, 1.0)),
    "frame_list": ("FrameList", "Frame list", (0.60, 0.80, 0.35, 1.0)),
    "frames": ("Frames", "Frames", (0.30, 0.75, 0.45, 1.0)),
    "database": ("Database", "Database", (0.55, 0.40, 0.75, 1.0)),
    "pairs": ("Pairs", "Pairs", (0.70, 0.45, 0.80, 1.0)),
    "cameras": ("Cameras", "Cameras", (0.30, 0.55, 0.90, 1.0)),
    "points": ("Points", "Points", (0.90, 0.35, 0.40, 1.0)),
    "markers": ("Markers", "Markers", (0.95, 0.80, 0.20, 1.0)),
    "planes": ("Planes", "Planes", (0.55, 0.85, 0.90, 1.0)),
    "shapes": ("Shapes", "Shapes", (0.45, 0.65, 0.65, 1.0)),
    "depth_maps": ("DepthMaps", "Depth maps", (0.50, 0.50, 0.55, 1.0)),
    "masks": ("Masks", "Masks", (0.85, 0.85, 0.85, 1.0)),
    "neighbours": ("Neighbours", "Neighbours", (0.65, 0.55, 0.45, 1.0)),
    "votes": ("Votes", "Votes", (0.80, 0.50, 0.60, 1.0)),
    "training_set": ("TrainingSet", "Training set", (0.35, 0.80, 0.80, 1.0)),
    "splats": ("Splats", "Splats", (0.95, 0.45, 0.75, 1.0)),
    "scene": ("Scene", "Scene", (1.00, 1.00, 1.00, 1.0)),
    "any": ("Any", "Any", (0.60, 0.60, 0.60, 1.0)),
}


# Value links (shader-editor style): a handle {"type": "float", "value": 5.0}. Unlinked value sockets show
# their own default_value on the node; float/int/bool convert into each other implicitly.
VALUE_TYPES = {
    "float": ("Float", "Value", (0.63, 0.63, 0.63, 1.0)),
    "int": ("Int", "Integer", (0.35, 0.55, 0.36, 1.0)),
    "bool": ("Bool", "Boolean", (0.80, 0.65, 0.84, 1.0)),
}
LINK_TYPES.update(VALUE_TYPES)


def idname(link_type: str) -> str:
    return "SplattingSocket" + LINK_TYPES[link_type][0]


IDNAME_TO_TYPE = {idname(t): t for t in LINK_TYPES}

# Extra links allowed besides same-type ones: (from type, to type). A photo Media plugs into Frames (§5).
CONVERSIONS = {("media", "frames")} | {(a, b) for a in VALUE_TYPES for b in VALUE_TYPES}


def link_type_of(socket_idname: str) -> str | None:
    t = IDNAME_TO_TYPE.get(socket_idname)
    if t is None and "_" in socket_idname:  # value socket variant with its own range, see value_socket()
        t = IDNAME_TO_TYPE.get(socket_idname.split("_", 1)[0])
    return t


def compatible(from_idname: str, to_idname: str) -> bool:
    a, b = link_type_of(from_idname), link_type_of(to_idname)
    if a is None or b is None:
        return False
    return a == b or b == "any" or (a, b) in CONVERSIONS


def convert_value(v, kind: str):
    if kind == "bool":
        return bool(v)
    if kind == "int":
        return int(round(float(v)))
    return float(v)


def _touch(self, context):
    from . import engine

    engine.touch()


def _value_prop(kind: str, opts: dict):
    o = dict(opts)
    o.setdefault("name", "Value")
    o["update"] = _touch
    if kind == "float":
        return bpy.props.FloatProperty(**o)
    if kind == "int":
        return bpy.props.IntProperty(**o)
    return bpy.props.BoolProperty(**o)


def _make_value_socket(kind: str, name: str, opts: dict):
    suffix, label, colour = VALUE_TYPES[kind]

    def draw(self, context, layout, node, text):
        if self.is_output or self.is_linked:
            layout.label(text=text or label)
        else:
            layout.prop(self, "default_value", text=text or label, slider=kind != "bool" and "min" in opts and "max" in opts)

    @classmethod
    def draw_color_simple(cls):
        return colour

    return type(name, (bpy.types.NodeSocket,), {
        "bl_idname": name, "bl_label": label, "link_type": kind, "draw": draw,
        "draw_color_simple": draw_color_simple, "__annotations__": {"default_value": _value_prop(kind, opts)},
    })


VALUE_CLASSES: dict[str, type] = {}


def value_socket(kind: str, **opts) -> str:
    """idname of a value socket with these property options (default, min, max, soft_min/max, subtype, unit,
    precision, step, description). Each distinct option set is its own registered class, so every parameter
    gets its own slider range, as shader nodes do."""
    if not opts:
        base = idname(kind)
        VALUE_CLASSES.setdefault(base, _make_value_socket(kind, base, {}))
        return base
    import hashlib

    key = hashlib.sha1(repr(sorted(opts.items())).encode()).hexdigest()[:10]
    name = f"{idname(kind)}_{key}"
    if name not in VALUE_CLASSES:
        VALUE_CLASSES[name] = _make_value_socket(kind, name, opts)
    return name


for _k in VALUE_TYPES:
    value_socket(_k)


def _make_socket(link_type: str):
    suffix, label, colour = LINK_TYPES[link_type]

    def draw(self, context, layout, node, text):
        layout.label(text=text or label)

    @classmethod
    def draw_color_simple(cls):
        return colour

    return type(
        idname(link_type),
        (bpy.types.NodeSocket,),
        dict(bl_idname=idname(link_type), bl_label=label, link_type=link_type, draw=draw,
             draw_color_simple=draw_color_simple),
    )


CLASSES = [_make_socket(t) for t in LINK_TYPES if t not in VALUE_TYPES]


def all_classes() -> list:
    """Data sockets plus every value socket variant created by the node modules (call after importing them)."""
    return [*CLASSES, *VALUE_CLASSES.values()]
