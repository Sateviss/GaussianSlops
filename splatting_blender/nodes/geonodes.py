"""Geometry Nodes (bridge): Points or Splats through a vanilla Geometry Nodes group, so filtering, cropping,
colouring and other geometry edits use Blender's own nodes. Bake builds the data as a point cloud (as the Viewer
shows it: Points with "Col" and their stored attributes, Splats as a Gaussian splat cloud with Blender's splat
attributes) on a hidden object, in the object's local space = the files' coordinates, placed where the Viewer
draws it (Object Info in Relative mode sees shapes in that space), adds the group as a modifier, reads the
evaluated point cloud back and writes it as a new Points or Splats file. It runs in Blender (the job queue's
in-Blender path), not in a worker. The group's own settings and the objects it reads are part of the hash
(`fingerprint`); edits of a mesh's vertices are not, so re-bake after editing one."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import bpy
import numpy as np

from ..core import coords as CO
from ..core import splats as splat_files
from ..engine import NodeError
from .base import SplattingNode, on_change
from .points import keep_mask

TYPES = [("POINTS", "Points", "Points through the group: a point cloud with Col and the stored attributes"),
         ("SPLATS", "Splats", "Gaussian splats through the group: a splat point cloud with Blender's splat "
                              "attributes (position, scale, rotation, radiance:base, radiance:sh_k)")]
COLLECTION = ".Splatting Geometry Nodes"
SKIP_PROPS = {"location", "location_absolute", "width", "height", "dimensions", "select", "show_options",
              "show_preview", "hide", "show_texture", "color", "use_custom_color", "label", "name", "color_tag",
              "warning_propagation"}


def _poll_group(self, tree):
    return tree.bl_idname == "GeometryNodeTree"


def _plain(v, depth=0):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, bpy.types.Object):
        return dict(object=v.name, matrix=[round(x, 6) for row in v.matrix_world for x in row],
                    data=getattr(v.data, "name", None))
    if isinstance(v, bpy.types.NodeTree):
        return fingerprint(v, depth + 1)
    if isinstance(v, bpy.types.ID):
        return v.name
    try:
        return [_plain(x, depth) for x in v]
    except TypeError:
        return str(v)


def fingerprint(tree, depth: int = 0) -> str:
    """A hash of everything in a Geometry Nodes group that changes its result: nodes, their settings and unlinked
    input values, links, the interface's defaults, nested groups, and the objects nodes point at (by name and
    placement). Not the layout."""
    if depth > 16:
        return "deep"
    nodes = []
    for n in sorted(tree.nodes, key=lambda n: n.name):
        props = {p.identifier: _plain(getattr(n, p.identifier), depth) for p in n.bl_rna.properties
                 if not p.is_readonly and p.identifier not in SKIP_PROPS and p.type != "COLLECTION"}
        if getattr(n, "node_tree", None) is not None:
            props["node_tree"] = fingerprint(n.node_tree, depth + 1)
        vals = [(s.identifier, _plain(s.default_value, depth)) for s in n.inputs
                if not s.is_linked and hasattr(s, "default_value")]
        nodes.append((n.bl_idname, n.name, n.mute, props, vals))
    links = sorted((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier, l.is_muted)
                   for l in tree.links)
    iface = [(i.item_type, getattr(i, "in_out", ""), getattr(i, "socket_type", ""),
              _plain(getattr(i, "default_value", None), depth)) for i in tree.interface.items_tree]
    text = json.dumps([nodes, links, iface], default=str, sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _collection():
    col = bpy.data.collections.get(COLLECTION)
    if col is None:
        col = bpy.data.collections.new(COLLECTION)
    scene = bpy.context.scene
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def _put(pc, key, kind, values, prop):
    a = pc.attributes.get(key) or pc.attributes.new(key, kind, "POINT")
    a.data.foreach_set(prop, np.ascontiguousarray(values, np.float32 if kind != "INT" else np.int32).ravel())


def points_cloud(h: dict):
    """Points as a point cloud in the files' coordinates (kept points only): Col and the stored columns."""
    path = Path(h.get("bake_dir") or "") / h["file"]
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    keep = keep_mask(h)
    n_all = len(d["xyz"])
    sel = np.flatnonzero(keep) if keep is not None and len(keep) == n_all else np.arange(n_all)
    pc = bpy.data.pointclouds.new(".splatting gn")
    pc.resize(len(sel))
    _put(pc, "position", "FLOAT_VECTOR", d["xyz"][sel], "vector")
    if "rgb" in d:
        rgba = np.c_[d["rgb"][sel] / 255.0, np.ones(len(sel))]
        _put(pc, "Col", "BYTE_COLOR", rgba, "color_srgb")
    for k, v in d.items():
        if k in ("xyz", "rgb") or v.ndim != 1 or len(v) != n_all:
            continue
        kind = "INT" if np.issubdtype(v.dtype, np.integer) or v.dtype == bool else "FLOAT"
        _put(pc, k, kind, v[sel], "value")
    return pc


def splats_cloud(h: dict):
    path = Path(h.get("bake_dir") or "") / (h.get("ply") or h["file"])
    z = splat_files.read(path)
    keep = keep_mask(h)
    if keep is not None:
        z = {k: v[keep] for k, v in z.items()}
    pc = bpy.data.pointclouds.new(".splatting gn")
    pc.resize(len(z["position"]))
    pc.type = "GAUSSIAN_SPLAT"
    _put(pc, "position", "FLOAT_VECTOR", z["position"], "vector")
    _put(pc, "scale", "FLOAT_VECTOR", z["scale"], "vector")
    _put(pc, "rotation", "QUATERNION", z["rotation"], "value")
    _put(pc, "radiance:base", "FLOAT4", np.c_[z["sh0"], z["opacity"]], "vector")
    for k in range(z["shN"].shape[1]):
        _put(pc, f"radiance:sh_{k}", "FLOAT_VECTOR", z["shN"][:, k], "vector")
    return pc


READ = {"FLOAT": ("value", 1), "INT": ("value", 1), "BOOLEAN": ("value", 1), "INT8": ("value", 1),
        "FLOAT_VECTOR": ("vector", 3), "FLOAT_COLOR": ("color", 4), "BYTE_COLOR": ("color_srgb", 4),
        "QUATERNION": ("value", 4), "FLOAT4": ("vector", 4), "FLOAT2": ("vector", 2)}


def read_attributes(pc) -> dict[str, np.ndarray]:
    """Every point attribute of an evaluated point cloud (hidden ones, starting with ".", left out)."""
    n, out = len(pc.points), {}
    for a in pc.attributes:
        if a.domain != "POINT" or a.name.startswith(".") or a.data_type not in READ:
            continue
        prop, width = READ[a.data_type]
        buf = np.empty(n * width, np.int32 if a.data_type in ("INT", "INT8") else
                       bool if a.data_type == "BOOLEAN" else np.float32)
        a.data.foreach_get(prop, buf)
        out[a.name] = buf.reshape(n, width) if width > 1 else buf
    return out


def evaluate(pc, group, matrix: np.ndarray) -> dict[str, np.ndarray]:
    """The point cloud through the group (on a hidden object placed at `matrix`); its points' attributes."""
    from mathutils import Matrix

    obj = bpy.data.objects.new(".splatting gn", pc)
    col = _collection()
    col.objects.link(obj)
    try:
        obj.matrix_world = Matrix(np.asarray(matrix).tolist())
        mod = obj.modifiers.new("Geometry Nodes", "NODES")
        mod.node_group = group
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        geo = bpy.types.GeometrySet.from_evaluated_object(obj.evaluated_get(dg))
        out_pc = geo.pointcloud
        if out_pc is None:
            raise NodeError(f"{group.name} gives no point cloud (its Group Output's Geometry must be points)")
        return read_attributes(out_pc)
    finally:
        bpy.data.objects.remove(obj)
        if pc.users == 0:
            bpy.data.pointclouds.remove(pc)
        if not col.objects:
            bpy.data.collections.remove(col)


def _on_type(self, context):
    self.sync_sockets()
    on_change(self, context)


class SplattingGeometryNodesNode(SplattingNode, bpy.types.Node):
    """Run Points or Splats through a Geometry Nodes group (Blender's own nodes: Delete Geometry, Store Named
    Attribute, Sample Nearest, Object Info, …) and keep the result. Geometry is in the files' coordinates,
    placed where the Viewer shows it. Baked in Blender"""

    bl_idname = "SplattingGeometryNodesNode"
    bl_label = "Geometry Nodes"
    bl_icon = "GEOMETRY_NODES"

    node_type = "geometry_nodes"
    node_version = 1
    in_blender = True
    hashed_props = ("data_type",)
    inputs_def = (("points", "Points", "points", False), ("splats", "Splats", "splats", False))
    input_tips = {"points": "The points to run through the group", "splats": "The splats to run through the group"}
    outputs_def = (("points", "Points", "points"), ("splats", "Splats", "splats"))
    output_tips = {"points": "The group's result: a new points file (positions, Col, the remaining attributes)",
                   "splats": "The group's result: a new splats file"}

    data_type: bpy.props.EnumProperty(name="Type", items=TYPES, default="POINTS", update=_on_type)
    node_group: bpy.props.PointerProperty(
        name="Node Group", type=bpy.types.NodeTree, poll=_poll_group, update=on_change,
        description="The Geometry Nodes group: its Geometry input gets the point cloud, its Geometry output is kept")

    def sync_sockets(self):
        super().sync_sockets()
        key = "points" if self.data_type == "POINTS" else "splats"
        for s in [*self.inputs, *self.outputs]:
            want = s.identifier == key
            if s.enabled != want:
                s.enabled = want

    def required(self) -> str:
        return "points" if self.data_type == "POINTS" else "splats"

    def hashed_settings(self, values):
        if self.node_group is None:
            raise NodeError("pick a Geometry Nodes group")
        return {**super().hashed_settings(values), "group": fingerprint(self.node_group)}

    def convert_inputs(self, inputs):
        if not inputs.get(self.required()):
            raise NodeError(f"connect {self.required().title()}")
        if self.node_group is None:
            raise NodeError("pick a Geometry Nodes group")
        return inputs

    def preview(self, inputs, values):
        return {"group": self.node_group.name} if self.node_group else {}

    def draw_settings(self, context, layout):
        layout.prop(self, "data_type", text="")
        row = layout.row(align=True)
        row.prop(self, "node_group", text="")
        op = row.operator("splatting.geonodes_new", text="", icon="ADD")
        op.tree, op.node = self.id_data.name, self.name

    def run_in_blender(self, inputs: dict, values: dict, out_dir: Path) -> dict:
        h = inputs[self.required()]
        out_dir = Path(out_dir)
        if self.data_type == "POINTS":
            a = evaluate(points_cloud(h), self.node_group, CO.display(h))
            xyz = a.pop("position", np.zeros((0, 3), np.float32)).astype(np.float32)
            cols = {"xyz": xyz}
            col = a.pop("Col", None)
            if col is not None:
                cols["rgb"] = np.clip(np.round(col[:, :3] * 255), 0, 255).astype(np.uint8)
            a.pop("radius", None)
            attrs = {}
            for k, v in a.items():
                if v.ndim == 1:
                    cols[k] = v.astype(np.int32) if v.dtype == bool else v
                    attrs[k] = "int" if np.issubdtype(cols[k].dtype, np.integer) else "float"
            np.savez(out_dir / "points.npz", **cols)
            handle = dict(type="points", file="points.npz", n=len(xyz), attributes=attrs, coords=h.get("coords"))
            return dict(outputs={"points": handle},
                        info={"points": f"{len(xyz):,} of {h.get('n', 0):,}", "group": self.node_group.name})
        a = evaluate(splats_cloud(h), self.node_group, CO.display(h))
        need = ["position", "scale", "rotation", "radiance:base"]
        missing = [k for k in need if k not in a]
        if missing:
            raise NodeError(f"the group's output lost the splat attributes {', '.join(missing)}")
        base = a["radiance:base"]
        k = 0
        while f"radiance:sh_{k}" in a:
            k += 1
        n = len(a["position"])
        shN = np.stack([a[f"radiance:sh_{i}"] for i in range(k)], 1) if k else np.zeros((n, 0, 3), np.float32)
        splat_files.write(out_dir / "splats.ply", a["position"], base[:, :3], shN, base[:, 3], a["scale"],
                          a["rotation"])
        handle = dict(type="splats", file="splats.ply", n=n, coords=h.get("coords"))
        return dict(outputs={"splats": handle},
                    info={"Gaussians": f"{n:,} of {h.get('n', 0):,}", "group": self.node_group.name})


class SPLATTING_OT_geonodes_new(bpy.types.Operator):
    """A new Geometry Nodes group for this node (Group Input → Group Output, Geometry through)"""

    bl_idname = "splatting.geonodes_new"
    bl_label = "New Geometry Nodes Group"
    bl_options = {"REGISTER", "UNDO"}

    tree: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree)
        node = tree.nodes.get(self.node) if tree else None
        if node is None:
            return {"CANCELLED"}
        g = bpy.data.node_groups.new(f"{node.name} Geometry", "GeometryNodeTree")
        g.is_modifier = True
        g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gi, go = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
        gi.location, go.location = (-200, 0), (200, 0)
        g.links.new(gi.outputs[0], go.inputs[0])
        node.node_group = g
        return {"FINISHED"}


CLASSES = [SplattingGeometryNodesNode, SPLATTING_OT_geonodes_new]
