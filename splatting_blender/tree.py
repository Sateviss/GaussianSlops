"""The "Splatting" node tree type."""

import bpy

from . import engine
from .sockets import compatible


class SplattingTree(bpy.types.NodeTree):
    """Video → COLMAP → Gaussian splats, one bakeable node per step"""

    bl_idname = engine.TREE_IDNAME
    bl_label = "Splatting"
    bl_icon = "OUTLINER_DATA_POINTCLOUD"

    def update(self):
        # Links between incompatible link types are drawn red and ignored by the evaluation.
        for link in self.links:
            ok = compatible(link.from_socket.bl_idname, link.to_socket.bl_idname)
            if link.from_node.bl_idname == "NodeReroute" or link.to_node.bl_idname == "NodeReroute":
                ok = True
            if link.is_valid != ok:
                link.is_valid = ok
        engine.touch()


CLASSES = [SplattingTree]
