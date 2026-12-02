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


def idname(link_type: str) -> str:
    return "SplattingSocket" + LINK_TYPES[link_type][0]


IDNAME_TO_TYPE = {idname(t): t for t in LINK_TYPES}

# Extra links allowed besides same-type ones: (from type, to type). A photo Media plugs into Frames (§5).
CONVERSIONS = {("media", "frames")}


def compatible(from_idname: str, to_idname: str) -> bool:
    a, b = IDNAME_TO_TYPE.get(from_idname), IDNAME_TO_TYPE.get(to_idname)
    if a is None or b is None:
        return False
    return a == b or b == "any" or (a, b) in CONVERSIONS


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


CLASSES = [_make_socket(t) for t in LINK_TYPES]
