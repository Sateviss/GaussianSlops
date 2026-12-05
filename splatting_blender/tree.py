"""The "Splatting" node tree type."""

import bpy

from . import engine
from .sockets import compatible, interface_type, interface_types


class SplattingTree(bpy.types.NodeTree):
    """Video → COLMAP → Gaussian splats, one bakeable node per step"""

    bl_idname = engine.TREE_IDNAME
    bl_label = "Splatting"
    bl_icon = "OUTLINER_DATA_POINTCLOUD"

    @classmethod
    def valid_socket_type(cls, idname):
        """The group interface's socket type menu: our link types only (sockets.interface_types)."""
        return idname in interface_types()

    def interface_update(self, context):
        """The group's inputs/outputs changed (N panel, Group tab): every group node using it follows."""
        from .nodes import groups

        groups.sync_all()
        engine.touch()

    def update(self):
        sync_reroutes(self)
        # A reroute dropped onto a link is wired in after this update runs: sync again once Blender is done.
        if any(n.bl_idname == "NodeReroute" for n in self.nodes):
            name = self.name
            bpy.app.timers.register(lambda: _resync(name), first_interval=0.0)
        # Links between incompatible link types are drawn red and ignored by the evaluation.
        from .nodes import groups

        groups.sync_all()  # group nodes follow their trees' interfaces
        for link in self.links:
            ok = compatible(link.from_socket.bl_idname, link.to_socket.bl_idname)
            if link.from_node.bl_idname == "NodeReroute" or link.to_node.bl_idname == "NodeReroute":
                ok = True
            if "NodeSocketVirtual" in (link.from_socket.bl_idname, link.to_socket.bl_idname):
                ok = True  # Group Input / Output's empty socket: Blender adds an interface item for it
            if link.is_valid != ok:
                link.is_valid = ok
        engine.touch()


def _reroute_type(node, seen=None) -> str | None:
    """Socket idname a reroute carries: from upstream (through other reroutes), else from what it feeds."""
    seen = seen if seen is not None else set()
    if node.name in seen:
        return None
    seen.add(node.name)
    for link in node.inputs[0].links if node.inputs else []:
        src = link.from_node
        if src.bl_idname != "NodeReroute":
            return link.from_socket.bl_idname
        t = _reroute_type(src, seen)
        if t:
            return t
    for link in node.outputs[0].links if node.outputs else []:
        dst = link.to_node
        if dst.bl_idname != "NodeReroute":
            return link.to_socket.bl_idname
        t = _reroute_type(dst, seen)
        if t:
            return t
    return None


def sync_reroutes(tree) -> None:
    """Reroutes take the type (and so the colour) of the socket they carry, as in Blender's own trees."""
    for n in tree.nodes:
        if n.bl_idname == "NodeReroute":
            t = _reroute_type(n)
            if t and n.socket_idname != t:
                try:
                    n.socket_idname = t
                except (TypeError, ValueError):
                    pass


def _resync(name: str) -> None:
    tree = bpy.data.node_groups.get(name)
    if tree is not None and tree.bl_idname == engine.TREE_IDNAME:
        sync_reroutes(tree)
    return None


CLASSES = [SplattingTree]
