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
    # A polygon mesh (meshes.py), e.g. Grid to Mesh of a Volume through the Geometry Nodes node.
    "mesh": ("Mesh", "Mesh", (0.00, 0.84, 0.64, 1.0)),
    "environment": ("Environment", "Environment", (0.95, 0.75, 0.55, 1.0)),
    "scene": ("Scene", "Scene", (1.00, 1.00, 1.00, 1.0)),
    # One number per element of a domain (every decoded video frame, every point, …), see core/arrays.py.
    "array": ("Array", "Array", (0.63, 0.63, 0.63, 1.0)),
    "any": ("Any", "Any", (0.60, 0.60, 0.60, 1.0)),
}

# Value links (shader-editor style): a handle {"type": "float", "value": 5.0}, carried by Blender's own Float,
# Integer, Boolean and Vector/Color sockets. Unlinked ones show their default_value on the node; float/int/bool
# convert into each other implicitly and into a vector (x = y = z), never back. A value socket that also takes an
# Array (works per element, like a Geometry Nodes field) is drawn as a diamond with a dot (accepts_array). A
# vector is three numbers ([x, y, z]; a colour is r, g, b).
VALUE_TYPES = ("float", "int", "bool", "vector")
NUMBER_TYPES = ("float", "int", "bool")
BUILTIN = {"float": "NodeSocketFloat", "int": "NodeSocketInt", "bool": "NodeSocketBool",
           "vector": "NodeSocketVector"}
# Blender's socket variants for a parameter's subtype/unit (they bring the unit display, and Factor/Percentage a
# slider); a parameter's own min/max is checked when the node runs (SplattingNode.check_param).
_VARIANTS = {"FACTOR": "Factor", "PERCENTAGE": "Percentage", "DISTANCE": "Distance", "LENGTH": "Distance",
             "PIXEL": "Pixel", "TIME_ABSOLUTE": "TimeAbsolute", "TIME": "Time", "ANGLE": "Angle"}


def idname(link_type: str) -> str:
    if link_type in BUILTIN:
        return BUILTIN[link_type]
    return "SplattingSocket" + LINK_TYPES[link_type][0]


IDNAME_TO_TYPE = {idname(t): t for t in LINK_TYPES}

# Extra links allowed besides same-type ones: (from type, to type).
CONVERSIONS = {(a, b) for a in NUMBER_TYPES for b in (*NUMBER_TYPES, "vector")}

# The add-on's own value sockets before it used Blender's: "SplattingSocketFloat[_<node type>_<parameter>]" etc.
_LEGACY = {"SplattingSocketFloat": "float", "SplattingSocketInt": "int", "SplattingSocketBool": "bool",
           "SplattingSocketVector": "vector"}


def link_type_of(socket_idname: str) -> str | None:
    t = IDNAME_TO_TYPE.get(socket_idname)
    if t is not None:
        return t
    if socket_idname.startswith("NodeSocket"):  # Blender's value sockets and their subtype variants
        if socket_idname.startswith(("NodeSocketVector", "NodeSocketColor")):
            return "vector"
        for kind in NUMBER_TYPES:
            if socket_idname.startswith(BUILTIN[kind]):
                return kind
        return None
    return _LEGACY.get(socket_idname.split("_", 1)[0])


def value_socket(kind: str, **opts) -> str:
    """Blender's socket type for a value parameter with these property options (subtype, unit)."""
    if kind == "vector":
        return "NodeSocketColor" if opts.get("subtype") == "COLOR" else BUILTIN[kind]
    variant = _VARIANTS.get(opts.get("subtype") or opts.get("unit") or "")
    name = BUILTIN[kind] + (variant or "")
    return name if variant and hasattr(bpy.types, name) else BUILTIN[kind]


def is_legacy(socket_idname: str) -> bool:
    return socket_idname.split("_", 1)[0] in _LEGACY


def accepts_array(sock) -> bool:
    """Whether a value socket also takes an Array: as its node defines it (SplattingNode.takes_array); group nodes,
    Group Input/Output and reroutes pass whatever comes, so theirs do."""
    fn = getattr(sock.node, "takes_array", None)
    return fn(sock) if fn is not None else True


def compatible(from_sock, to_sock) -> bool:
    """Static check (drawn red when False). A per-element value output may carry a single number or an Array,
    so it is allowed into Array inputs too; the evaluation reports a mismatch on the node."""
    a, b = link_type_of(from_sock.bl_idname), link_type_of(to_sock.bl_idname)
    if a is None or b is None:
        return False
    if a == b or b == "any" or (a, b) in CONVERSIONS:
        return True
    if a == "array" and b in VALUE_TYPES:
        return accepts_array(to_sock)
    return b == "array" and a in VALUE_TYPES and accepts_array(from_sock)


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


def set_value(sock, v) -> None:
    """A socket's (or group interface socket's) default_value from a plain value (a colour gets alpha 1)."""
    if v is None or not hasattr(sock, "default_value"):
        return
    kind = link_type_of(getattr(sock, "bl_socket_idname", sock.bl_idname))
    if kind is None:
        return
    try:
        v = convert_value(v, kind)
        if kind == "vector" and len(sock.default_value) == 4:
            v = [*v, 1.0]
        sock.default_value = v
    except (TypeError, ValueError):
        pass


def get_value(sock):
    """A socket's default_value as a plain value (None without one)."""
    v = getattr(sock, "default_value", None)
    return tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v


def apply_shape(sock) -> None:
    """Diamond = an Array, diamond with a dot = a number or an Array (as Geometry Nodes draws fields)."""
    t = link_type_of(sock.bl_idname)
    shape = "DIAMOND" if t == "array" else "DIAMOND_DOT" if t in VALUE_TYPES and accepts_array(sock) else "CIRCLE"
    if sock.display_shape != shape:
        sock.display_shape = shape


def retype(socks, sock, socket_idname: str):
    """Replace a socket by one of another type in its place, keeping its links, name, tooltip and value."""
    tree = sock.id_data
    ident, name, tip, out = sock.identifier, sock.name, sock.description, sock.is_output
    multi, enabled, hide = sock.is_multi_input, sock.enabled, sock.hide  # enabled: nodes hide unused inputs
    ends = [l.to_socket if out else l.from_socket for l in sock.links]
    value, k = get_value(sock), list(socks).index(sock)
    socks.remove(sock)
    new = (socks.new(socket_idname, name, identifier=ident) if out
           else socks.new(socket_idname, name, identifier=ident, use_multi_input=multi))
    new.description = tip
    new.enabled, new.hide = enabled, hide
    socks.move(len(socks) - 1, k)
    set_value(new, value)
    for e in ends:
        if new.is_output:
            tree.links.new(new, e)
        else:
            tree.links.new(e, new)
    apply_shape(new)
    return new


def interface_type(socket_idname: str) -> str:
    """Socket type for a group's input/output: Blender's type for a value, ours for data, else Any."""
    t = link_type_of(socket_idname)
    if t is None:
        return idname("any")
    if t in VALUE_TYPES:
        return socket_idname if socket_idname.startswith("NodeSocket") else idname(t)
    return idname(t)


def valid_interface_type(socket_idname: str) -> bool:
    """What a group interface may hold (the tree's socket type menu): our link types and Blender's value types
    (Float, Integer, Boolean, Vector, Color and their subtypes)."""
    return socket_idname in IDNAME_TO_TYPE or (socket_idname.startswith("NodeSocket")
                                                 and link_type_of(socket_idname) in VALUE_TYPES)


def _touch(self, context):
    from . import engine

    engine.touch()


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

# Legacy value sockets stay registered (hidden from the menu by the tree), so saved trees load with readable
# values that the nodes' sync_sockets moves onto Blender's sockets; an unregistered class loads as
# NodeSocketUndefined, its value gone.
LEGACY_CLASSES: dict[str, type] = {}


def legacy_socket(kind: str, owner: str = "", array: bool = False, default=None) -> None:
    """`default`: the parameter's default, which a saved socket that was never edited reads (Blender stores
    only changed values), so it must match what the class had."""
    name = "SplattingSocket" + {"float": "Float", "int": "Int", "bool": "Bool", "vector": "Vector"}[kind] + (
        f"_{owner}" if owner else "_array" if array else "")
    if name in LEGACY_CLASSES:
        return
    o = dict(name="Value", update=_touch)
    if default is not None:
        o["default"] = default
    prop = {"float": bpy.props.FloatProperty, "int": bpy.props.IntProperty, "bool": bpy.props.BoolProperty,
            "vector": lambda **o: bpy.props.FloatVectorProperty(size=3, **o)}[kind](**o)
    LEGACY_CLASSES[name] = type(name, (bpy.types.NodeSocket,), {
        "bl_idname": name, "bl_label": "Value",
        "draw": lambda self, context, layout, node, text: layout.label(text=text),
        "draw_color_simple": classmethod(lambda cls: (0.63, 0.63, 0.63, 1.0)),
        "__annotations__": {"default_value": prop},
    })


for _k in VALUE_TYPES:
    legacy_socket(_k)
    legacy_socket(_k, array=True)


def all_classes() -> list:
    """Data sockets plus the legacy value sockets made by the node modules (call after importing them)."""
    return [*CLASSES, *LEGACY_CLASSES.values()]
