"""Node groups (BLENDER_PLAN.md §14 Modules), as Blender's own trees have them: Ctrl G groups the selected nodes,
Tab enters and leaves a group, Ctrl Alt G ungroups, Add → Group adds Group Input / Group Output and any Splatting
group. Blender gives add-on trees none of this (Ctrl G and Tab poll false, and a custom group node gets no sockets
from its tree's interface), so the operators here do it with Blender's own pieces: the node clipboard moves the
nodes (their own copy callbacks run), `SpaceNodeEditor.path` enters and leaves, and the tree's interface lists the
group's sockets. The engine evaluates each group node with its own inputs (engine.py, node groups)."""

from __future__ import annotations

import bpy
from mathutils import Vector

from .. import engine
from ..sockets import apply_shape, get_value, interface_type, retype, set_value
from .base import SplattingNode, state_color  # noqa: F401 - state_color: the timer colours groups too

IO = ("NodeGroupInput", "NodeGroupOutput")
TAG = "_splatting_tag"


def _want(item) -> tuple:
    """(identifier, socket type, name, tooltip, default value) of an interface socket."""
    return item.identifier, item.bl_socket_idname, item.name, item.description, get_value(item)


def interface_sockets(tree, in_out: str) -> list:
    return [i for i in tree.interface.items_tree if i.item_type == "SOCKET" and i.in_out == in_out]


class SplattingGroupNode(SplattingNode, bpy.types.NodeCustomGroup):
    """A Splatting node group: its nodes run with the inputs given here, each use on its own (Tab to edit)"""

    bl_idname = engine.GROUP_IDNAME
    bl_label = "Group"
    bl_icon = "NODETREE"
    bl_width_default = 200

    node_type = "group"
    kind = "GROUP"

    def init(self, context):
        self.sync_sockets()

    def copy(self, node):
        pass

    def free(self):
        engine.touch()

    def outdated(self) -> bool:
        return False

    def want(self) -> tuple[list, list]:
        t = engine.group_tree(self)
        if t is None:
            return [], []
        return ([_want(i) for i in interface_sockets(t, "INPUT")], [_want(i) for i in interface_sockets(t, "OUTPUT")])

    def sockets_match(self) -> bool:
        wi, wo = self.want()
        return ([(s.identifier, s.bl_idname) for s in self.inputs] == [w[:2] for w in wi]
                and [(s.identifier, s.bl_idname) for s in self.outputs] == [w[:2] for w in wo])

    def sync_sockets(self):
        """The group's inputs and outputs from its tree's interface (links kept where the socket stays)."""
        wi, wo = self.want()
        for socks, want in ((self.inputs, wi), (self.outputs, wo)):
            idents = {w[0] for w in want}
            for s in [s for s in socks if s.identifier not in idents]:
                socks.remove(s)
            for k, (ident, idn, name, tip, default) in enumerate(want):
                s = next((x for x in socks if x.identifier == ident), None)
                if s is None:
                    s = socks.new(idn, name, identifier=ident)
                    set_value(s, default)
                elif s.bl_idname != idn:  # the input's type changed: links and value stay
                    s = retype(socks, s, idn)
                apply_shape(s)
                i = list(socks).index(s)
                if i != k:
                    socks.move(i, k)
                if s.name != name:
                    s.name = name
                if s.description != tip:
                    s.description = tip

    def takes_array(self, sock) -> bool:
        """A group's value inputs pass Arrays through to the nodes inside, which check them."""
        return True

    def draw_label(self):
        t = engine.group_tree(self)
        return t.name if t is not None else "Group"

    def draw_buttons(self, context, layout):
        layout.template_ID(self, "node_tree")
        self.draw_status(context, layout, full=False)

    def draw_buttons_ext(self, context, layout):
        layout.template_ID(self, "node_tree")
        params = [s for s in self.inputs if not s.is_linked and hasattr(s, "default_value")]
        if params:
            col = layout.column(align=True)
            for s in params:
                col.prop(s, "default_value", text=s.name)
        self.draw_status(context, layout, full=True)

    def draw_status(self, context, layout, full):
        r = engine.result(self)
        col = layout.column(align=True)
        if r.error:
            col.label(text=r.error, icon="ERROR")
        for k, v in (r.info or {}).items():
            col.label(text=f"{k}: {v}")
        if (r.info or {}).get("bakes inside"):
            row = layout.row(align=True)
            sub = row.row(align=True)
            sub.enabled = r.state in ("missing", "stale", "failed", "error")
            op = sub.operator("splatting.bake", text="Bake", icon="RENDER_STILL")
            op.tree, op.node = self.id_data.name, self.name


def sync_all() -> None:
    """Every group node's sockets from its tree's interface (cheap when nothing changed)."""
    for t in engine.splatting_trees():
        for n in t.nodes:
            if engine.is_group(n) and not n.sockets_match():
                n.sync_sockets()


# ---- operators -------------------------------------------------------------------------------------------

def _editor(context):
    sp = context.space_data
    tree = getattr(sp, "edit_tree", None)
    return (sp, tree) if tree is not None and tree.bl_idname == engine.TREE_IDNAME else (None, None)


def _prefix(tree) -> tuple[str, tuple]:
    """(top tree, prefix) of the instance the editor shows of `tree` (a top tree: itself, ())."""
    inst = engine.instance_of(tree)
    return inst if inst is not None else (tree.name, ())


class _GroupOp:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _editor(context)[1] is not None


class SPLATTING_OT_group_edit(_GroupOp, bpy.types.Operator):
    """Edit the selected group (Tab), or leave the group shown (Tab with no group selected, Ctrl Tab)"""

    bl_idname = "splatting.group_edit"
    bl_label = "Edit Group"

    exit: bpy.props.BoolProperty(name="Exit", default=False)

    def execute(self, context):
        sp, tree = _editor(context)
        node = tree.nodes.active
        if not self.exit and node is not None and node.select and engine.is_group(node) \
                and engine.group_tree(node) is not None:
            top, prefix = _prefix(tree)
            engine.show_instance(node.node_tree.name, top, (*prefix, node.name))
            sp.path.append(node.node_tree, node=node)
            return {"FINISHED"}
        if len(sp.path) > 1:
            sp.path.pop()
            return {"FINISHED"}
        return {"CANCELLED"}


def _tag(nodes) -> dict:
    for i, n in enumerate(nodes):
        n[TAG] = i
    return {i: n for i, n in enumerate(nodes)}


def _tagged(tree) -> dict:
    out = {}
    for n in tree.nodes:
        if TAG in n:
            out[n[TAG]] = n
            del n[TAG]
    return out


def _copy_paste(context, sp, nodes, dest, parent_node=None) -> dict:
    """Copy `nodes` (of the shown tree) into `dest` with Blender's node clipboard, so every node's own copy
    callback runs and links between them stay. Returns {original: copy}."""
    src = sp.edit_tree
    originals = _tag(nodes)
    for n in src.nodes:
        n.select = n in nodes
    bpy.ops.node.clipboard_copy()
    for n in nodes:
        del n[TAG]
    entered = dest != src
    if entered:
        sp.path.append(dest, node=parent_node)
    for n in dest.nodes:
        n.select = False
    bpy.ops.node.clipboard_paste()
    copies = _tagged(dest)
    if entered:
        sp.path.pop()
    return {originals[i]: c for i, c in copies.items() if i in originals}


def _centre(nodes) -> Vector:
    pts = [n.location_absolute.copy() for n in nodes]
    return sum(pts, Vector((0.0, 0.0))) / max(1, len(pts))


class SPLATTING_OT_group_make(_GroupOp, bpy.types.Operator):
    """Make a group of the selected nodes (Ctrl G): links to the other nodes become the group's inputs and
    outputs"""

    bl_idname = "splatting.group_make"
    bl_label = "Make Group"

    def execute(self, context):
        sp, tree = _editor(context)
        sel = [n for n in tree.nodes if n.select and n.bl_idname not in IO]
        if not sel:
            self.report({"WARNING"}, "Select the nodes to group")
            return {"CANCELLED"}
        inside = set(sel)
        top, prefix = _prefix(tree)
        centre = _centre(sel)
        group = bpy.data.node_groups.new("NodeGroup", engine.TREE_IDNAME)
        gnode = tree.nodes.new(engine.GROUP_IDNAME)
        gnode.node_tree = group
        gnode.location = centre
        copies = _copy_paste(context, sp, sel, group, gnode)
        for o, c in copies.items():
            if c.parent is None:
                c.location = o.location_absolute - centre
        gi, go = group.nodes.new("NodeGroupInput"), group.nodes.new("NodeGroupOutput")
        xs = [c.location.x for c in copies.values()] or [0.0]
        gi.location, go.location = (min(xs) - 300, 0), (max(xs) + 300, 0)
        # Links crossing the selection: one group input per outside source, one output per inside source.
        ins, outs, targets = {}, {}, {}
        for link in list(tree.links):
            a, b = link.from_node in inside, link.to_node in inside
            if a == b:
                continue
            fs, ts = link.from_socket, link.to_socket
            key = fs.as_pointer()
            if b:  # outside → inside: one group input per outside output socket
                if key not in ins:
                    item = group.interface.new_socket(ts.name, in_out="INPUT", socket_type=_iface_type(ts))
                    _copy_param(item, ts)
                    ins[key] = (fs, item.identifier)
                group.links.new(_by_id(gi.outputs, ins[key][1]), _by_id(copies[link.to_node].inputs, ts.identifier))
            else:  # inside → outside: one group output per inside output socket
                if key not in outs:
                    item = group.interface.new_socket(fs.name, in_out="OUTPUT", socket_type=_iface_type(fs))
                    outs[key] = item.identifier
                    group.links.new(_by_id(copies[link.from_node].outputs, fs.identifier),
                                    _by_id(go.inputs, item.identifier))
                targets.setdefault(key, []).append(ts)
        gnode.sync_sockets()
        for fs, ident in ins.values():
            tree.links.new(fs, _by_id(gnode.inputs, ident))
        for key, ident in outs.items():
            for ts in targets[key]:
                tree.links.new(_by_id(gnode.outputs, ident), ts)
        for n in sel:
            tree.nodes.remove(n)
        for n in tree.nodes:
            n.select = False
        gnode.select = True
        tree.nodes.active = gnode
        engine.show_instance(group.name, top, (*prefix, gnode.name))
        engine.touch()
        return {"FINISHED"}


def _iface_type(sock) -> str:
    """Socket type for a group interface item (sockets.interface_type)."""
    return interface_type(sock.bl_idname)


def _copy_param(item, sock) -> None:
    """A group input made for a node parameter gets its value, range and tooltip (as Blender's own grouping does)."""
    set_value(item, get_value(sock))
    item.description = sock.description
    opts = sock.node.param_opts(sock.identifier) if hasattr(sock.node, "param_opts") else {}
    for key, attr in (("min", "min_value"), ("max", "max_value")):
        if key in opts and hasattr(item, attr):
            setattr(item, attr, opts[key])


def _by_id(socks, identifier):
    return next((s for s in socks if s.identifier == identifier), None)


class SPLATTING_OT_group_ungroup(_GroupOp, bpy.types.Operator):
    """Put the selected groups' nodes back in this tree (Ctrl Alt G)"""

    bl_idname = "splatting.group_ungroup"
    bl_label = "Ungroup"

    def execute(self, context):
        sp, tree = _editor(context)
        groups = [n for n in tree.nodes if n.select and engine.is_group(n) and engine.group_tree(n) is not None]
        if not groups:
            return {"CANCELLED"}
        for g in groups:
            inner = g.node_tree
            nodes = [n for n in inner.nodes if n.bl_idname not in IO]
            if not nodes:
                tree.nodes.remove(g)
                continue
            sp.path.append(inner, node=g)
            copies = _copy_paste(context, sp, nodes, tree)
            sp.path.pop()
            centre = _centre(nodes)
            for o, c in copies.items():
                if c.parent is None:
                    c.location = o.location_absolute - centre + g.location_absolute
            for link in inner.links:
                f, t = link.from_node, link.to_node
                if f.bl_idname == "NodeGroupInput" and t in copies:
                    outer = _by_id(g.inputs, link.from_socket.identifier)
                    for ol in (outer.links if outer is not None else []):
                        tree.links.new(ol.from_socket, _by_id(copies[t].inputs, link.to_socket.identifier))
                elif t.bl_idname == "NodeGroupOutput" and f in copies:
                    outer = _by_id(g.outputs, link.to_socket.identifier)
                    for ol in (outer.links if outer is not None else []):
                        tree.links.new(_by_id(copies[f].outputs, link.from_socket.identifier), ol.to_socket)
            tree.nodes.remove(g)
        engine.touch()
        return {"FINISHED"}


class SPLATTING_OT_add_group(_GroupOp, bpy.types.Operator):
    """Add a group node using this Splatting node group"""

    bl_idname = "splatting.add_group"
    bl_label = "Add Group"

    group: bpy.props.StringProperty(options={"HIDDEN"})

    def invoke(self, context, event):
        sp, tree = _editor(context)
        g = bpy.data.node_groups.get(self.group)
        if g is None or g == tree:
            return {"CANCELLED"}
        for n in tree.nodes:
            n.select = False
        node = tree.nodes.new(engine.GROUP_IDNAME)
        node.node_tree = g
        node.sync_sockets()
        node.location = sp.cursor_location
        node.select = True
        tree.nodes.active = node
        engine.touch()
        return bpy.ops.node.translate_attach_remove_on_cancel("INVOKE_DEFAULT")


def draw_group_menu(self, context):
    layout = self.layout
    for idn, text in (("NodeGroupInput", "Group Input"), ("NodeGroupOutput", "Group Output")):
        op = layout.operator("node.add_node", text=text)
        op.type, op.use_transform = idn, True
    _sp, tree = _editor(context)
    groups = [t for t in engine.splatting_trees() if t != tree and _uses(t, tree) is False]
    if groups:
        layout.separator()
    for t in sorted(groups, key=lambda t: t.name):
        layout.operator(SPLATTING_OT_add_group.bl_idname, text=t.name, icon="NODETREE").group = t.name


def _uses(t, target, depth=0) -> bool:
    """True when group tree `t` contains `target` (directly or deeper): adding it there would recurse."""
    if t == target:
        return True
    if depth > 16:
        return True
    return any(_uses(n.node_tree, target, depth + 1) for n in t.nodes
               if engine.is_group(n) and engine.group_tree(n) is not None)


class NODE_MT_SplattingGroupMenu(bpy.types.Menu):
    bl_idname = "NODE_MT_SplattingGroupMenu"
    bl_label = "Group"
    draw = draw_group_menu


KEYMAP = [  # (operator, key, modifiers, properties)
    (SPLATTING_OT_group_make.bl_idname, "G", dict(ctrl=True), {}),
    (SPLATTING_OT_group_ungroup.bl_idname, "G", dict(ctrl=True, alt=True), {}),
    (SPLATTING_OT_group_edit.bl_idname, "TAB", {}, dict(exit=False)),
    (SPLATTING_OT_group_edit.bl_idname, "TAB", dict(ctrl=True), dict(exit=True)),
]

CLASSES = [SplattingGroupNode, SPLATTING_OT_group_edit, SPLATTING_OT_group_make, SPLATTING_OT_group_ungroup,
           SPLATTING_OT_add_group, NODE_MT_SplattingGroupMenu]
