"""Link types (BLENDER_PLAN.md §5). Every link carries a small JSON handle, never the data itself."""

import bpy

# handle "type" → (socket idname suffix, label, colour)
LINK_TYPES = {
    "media": ("Media", "Media", (0.85, 0.55, 0.20, 1.0)),
    "video_frames": ("VideoFrames", "Video Frames", (0.75, 0.75, 0.30, 1.0)),
    "frames": ("Frames", "Frames", (0.30, 0.75, 0.45, 1.0)),
    "database": ("Database", "Database", (0.55, 0.40, 0.75, 1.0)),
    "pairs": ("Pairs", "Pairs", (0.70, 0.45, 0.80, 1.0)),
    "cameras": ("Cameras", "Cameras", (0.30, 0.55, 0.90, 1.0)),
    # Frames and their cameras in one link (one bake: the images and a COLMAP model whose cameras match them).
    "views": ("Views", "Views", (0.20, 0.70, 0.95, 1.0)),
    "points": ("Points", "Points", (0.90, 0.35, 0.40, 1.0)),
    "markers": ("Markers", "Markers", (0.95, 0.80, 0.20, 1.0)),
    "planes": ("Planes", "Planes", (0.55, 0.85, 0.90, 1.0)),
    "shapes": ("Shapes", "Shapes", (0.45, 0.65, 0.65, 1.0)),
    "depth_maps": ("DepthMaps", "Depth Maps", (0.50, 0.50, 0.55, 1.0)),
    "masks": ("Masks", "Masks", (0.85, 0.85, 0.85, 1.0)),
    "neighbours": ("Neighbours", "Neighbours", (0.65, 0.55, 0.45, 1.0)),
    "training_set": ("TrainingSet", "Training Set", (0.35, 0.80, 0.80, 1.0)),
    "splats": ("Splats", "Splats", (0.95, 0.45, 0.75, 1.0)),
    # Voxels on a regular grid (volumes.py): a Volume object / Geometry Nodes grids in Blender.
    "volume": ("Volume", "Volume", (0.40, 0.75, 0.60, 1.0)),
    "environment": ("Environment", "Environment", (0.95, 0.75, 0.55, 1.0)),
    "scene": ("Scene", "Scene", (1.00, 1.00, 1.00, 1.0)),
    # One number per element of a domain (every decoded video frame, every point, …), see core/arrays.py.
    "array": ("Array", "Array", (0.63, 0.63, 0.63, 1.0)),
    "any": ("Any", "Any", (0.60, 0.60, 0.60, 1.0)),
}


# Value links (shader-editor style): a handle {"type": "float", "value": 5.0}. Unlinked value sockets show
# their own default_value on the node; float/int/bool convert into each other implicitly and into a vector
# (x = y = z), never back. A value socket made with `array=True` (diamond, like a Geometry Nodes field) also
# takes an Array and then works per element. A vector is three numbers ([x, y, z]; a colour is r, g, b).
VALUE_TYPES = {
    "float": ("Float", "Value", (0.63, 0.63, 0.63, 1.0)),
    "int": ("Int", "Integer", (0.35, 0.55, 0.36, 1.0)),
    "bool": ("Bool", "Boolean", (0.80, 0.65, 0.84, 1.0)),
    "vector": ("Vector", "Vector", (0.39, 0.39, 0.78, 1.0)),
}
NUMBER_TYPES = ("float", "int", "bool")
LINK_TYPES.update(VALUE_TYPES)


def idname(link_type: str) -> str:
    return "SplattingSocket" + LINK_TYPES[link_type][0]


IDNAME_TO_TYPE = {idname(t): t for t in LINK_TYPES}

# Extra links allowed besides same-type ones: (from type, to type).
CONVERSIONS = {(a, b) for a in NUMBER_TYPES for b in (*NUMBER_TYPES, "vector")}


def link_type_of(socket_idname: str) -> str | None:
    t = IDNAME_TO_TYPE.get(socket_idname)
    if t is None and "_" in socket_idname:  # value socket variant with its own range, see value_socket()
        t = IDNAME_TO_TYPE.get(socket_idname.split("_", 1)[0])
    return t


def accepts_array(socket_idname: str) -> bool:
    cls = VALUE_CLASSES.get(socket_idname)
    return bool(cls and cls.accepts_array)


def compatible(from_idname: str, to_idname: str) -> bool:
    """Static check (drawn red when False). A per-element value output may carry a single number or an Array,
    so it is allowed into Array inputs too; the evaluation reports a mismatch on the node."""
    a, b = link_type_of(from_idname), link_type_of(to_idname)
    if a is None or b is None:
        return False
    if a == b or b == "any" or (a, b) in CONVERSIONS:
        return True
    if a == "array" and b in VALUE_TYPES:
        return accepts_array(to_idname)
    return b == "array" and a in VALUE_TYPES and accepts_array(from_idname)


def convert_value(v, kind: str):
    if kind == "vector":
        if isinstance(v, (int, float, bool)):
            return [float(v)] * 3
        return [float(x) for x in list(v)[:3]]
    if isinstance(v, (list, tuple)) or hasattr(v, "__len__") and not isinstance(v, str):
        raise ValueError("a vector can't go into a single number: split it with Separate XYZ")
    if kind == "bool":
        return bool(v)
    if kind == "int":
        return int(round(float(v)))
    return float(v)


def shape_for(socket_idname: str) -> str:
    """Diamond = an Array, diamond with a dot = a number or an Array (as Geometry Nodes draws fields)."""
    if link_type_of(socket_idname) == "array":
        return "DIAMOND"
    return "DIAMOND_DOT" if accepts_array(socket_idname) else "CIRCLE"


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
    if kind == "vector":
        return bpy.props.FloatVectorProperty(size=3, **o)
    return bpy.props.BoolProperty(**o)


def _make_value_socket(kind: str, name: str, opts: dict, array: bool = False):
    suffix, label, colour = VALUE_TYPES[kind]

    def draw(self, context, layout, node, text):
        if self.is_output or self.is_linked:
            layout.label(text=text or label)
        elif kind == "vector" and opts.get("subtype") != "COLOR":
            col = layout.column(align=True)
            col.label(text=text or label)
            col.prop(self, "default_value", text="")
        else:
            layout.prop(self, "default_value", text=text or label, slider=kind != "bool" and "min" in opts and "max" in opts)

    @classmethod
    def draw_color_simple(cls):
        return colour

    return type(name, (bpy.types.NodeSocket,), {
        # The Array-taking variant has its own name in the group interface's socket type menu.
        "bl_idname": name, "bl_label": f"{label} or Array" if array and not opts else label, "link_type": kind, "accepts_array": array, "draw": draw,
        "draw_color_simple": draw_color_simple,
        "__annotations__": {"default_value": _value_prop(kind, opts)},
    })


VALUE_CLASSES: dict[str, type] = {}


def value_socket(kind: str, array: bool = False, owner: str = "", **opts) -> str:
    """idname of a value socket with these property options (default, min, max, soft_min/max, subtype, unit,
    precision, step, description). Each parameter (`owner` = "<node type>_<parameter>") is its own registered
    class, so it gets its own slider range, as shader nodes do. The name depends only on the owner, so changing
    a range or tooltip keeps the sockets of saved trees. `array=True`: the socket also takes Arrays."""
    name = idname(kind) + (f"_{owner}" if owner else "_array" if array else "")
    if name not in VALUE_CLASSES:
        VALUE_CLASSES[name] = _make_value_socket(kind, name, opts, array)
    return name


for _k in VALUE_TYPES:
    value_socket(_k)
    value_socket(_k, array=True)


def interface_type(socket_idname: str) -> str:
    """Socket type for a group's input/output: the plain type, or the Array-taking variant of a value type (a
    parameter's own range stays on its node). Anything else becomes Any."""
    t = link_type_of(socket_idname)
    if t is None:
        return idname("any")
    if t in VALUE_TYPES:
        return value_socket(t, array=accepts_array(socket_idname))
    return idname(t)


def interface_types() -> set[str]:
    """What a group interface may hold (the tree's socket type menu): every link type and the Array-taking value
    variants, not each parameter's own value socket, nor Blender's built-in sockets."""
    return {idname(t) for t in LINK_TYPES} | {value_socket(k, array=True) for k in VALUE_TYPES}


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
