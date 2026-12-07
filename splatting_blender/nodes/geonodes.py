"""Geometry Nodes (bridge): Points, Splats or a Volume through a vanilla Geometry Nodes group, so filtering,
cropping, colouring, meshing and other geometry edits use Blender's own nodes. Bake builds the data on a hidden
object, in the object's local space = the files' coordinates, placed where the Viewer draws it (Object Info in
Relative mode sees shapes in that space): Points as a point cloud with "Col" and their stored attributes, Splats as
a Gaussian splat cloud with Blender's splat attributes, a Volume as a Volume object reading its `volume.vdb` (grids
`density`, `views`, `color`). It adds the group as a modifier and keeps what the group gives, by the node's Output:
the same type (a Volume is read back with Grid to Points: active voxels with density > 0.5 on the input's grid), a
Mesh or Points. It runs in Blender (the job queue's in-Blender path), not in a worker. The group's own settings,
its inputs' defaults (drawn on the node, as a modifier panel shows them) and the objects it reads, with their mesh
vertices, are part of the hash (`fingerprint`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import bpy
import numpy as np

from .. import meshes, volumes
from ..core import coords as CO
from ..core import splats as splat_files
from ..engine import NodeError
from .base import SplattingNode, on_change
from .points import keep_mask

TYPES = [("POINTS", "Points", "Points through the group: a point cloud with Col and the stored attributes"),
         ("SPLATS", "Splats", "Gaussian splats through the group: a splat point cloud with Blender's splat "
                              "attributes (position, scale, rotation, radiance:base, radiance:sh_k)"),
         ("VOLUME", "Volume", "A Volume through the group: a Volume object with the grids density (1 in every "
                              "voxel), views and color (linear RGB)")]
OUTPUTS = [("SAME", "Same Type", "Keep the input's type: Points → Points, Splats → Splats, Volume → Volume (the "
                                 "active voxels of the group's density grid with density > 0.5, on the input's grid)"),
           ("MESH", "Mesh", "The group's mesh (e.g. Grid to Mesh), with its Col per vertex"),
           ("POINTS", "Points", "The group's point cloud (e.g. Grid to Points) as Points")]
COLLECTION = ".Splatting Geometry Nodes"
READBACK = ".Splatting Volume Readback"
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
                    data=getattr(v.data, "name", None), geometry=_geometry_hash(v))
    if isinstance(v, bpy.types.Collection):  # its objects (children's included), placed and with their meshes
        return dict(collection=v.name, objects=[_plain(o, depth) for o in sorted(v.all_objects, key=lambda o: o.name)])
    if isinstance(v, bpy.types.NodeTree):
        return fingerprint(v, depth + 1)
    if isinstance(v, bpy.types.ID):
        return v.name
    try:
        return [_plain(x, depth) for x in v]
    except TypeError:
        return str(v)


def _geometry_hash(obj) -> str | None:
    """A hash of a mesh object's vertex positions and faces (its own mesh, before modifiers), so editing the mesh
    makes the bake stale."""
    me = obj.data if obj.type == "MESH" else None
    if me is None:
        return None
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    corners = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", corners)
    h = hashlib.sha1(np.round(co, 6).tobytes())
    h.update(corners.tobytes())
    return h.hexdigest()[:16]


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


def volume_data(h: dict):
    """A Volume data-block reading the voxels' `volume.vdb` (the Viewer's file)."""
    vol = bpy.data.volumes.new(".splatting gn")
    vol.filepath = str(volumes.vdb_file(h))
    return vol


def evaluate(data, groups, matrix: np.ndarray, read):
    """`data` through the groups (modifiers in this order, on a hidden object placed at `matrix`): `read` gets the
    evaluated GeometrySet while the object exists and returns what to keep."""
    from mathutils import Matrix

    obj = bpy.data.objects.new(".splatting gn", data)
    col = _collection()
    col.objects.link(obj)
    try:
        obj.matrix_world = Matrix(np.asarray(matrix).tolist())
        for g in groups:
            mod = obj.modifiers.new("Geometry Nodes", "NODES")
            mod.node_group = g
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        geo = bpy.types.GeometrySet.from_evaluated_object(obj.evaluated_get(dg))
        return read(geo)
    finally:
        bpy.data.objects.remove(obj)
        if data.users == 0:
            {bpy.types.PointCloud: bpy.data.pointclouds, bpy.types.Volume: bpy.data.volumes}[type(data)].remove(data)
        if not col.objects:
            bpy.data.collections.remove(col)


def _points_of(group):
    def read(geo):
        if geo.pointcloud is None:
            raise NodeError(f"{group.name} gives no point cloud (its Group Output's Geometry must be points)")
        return read_attributes(geo.pointcloud)
    return read


def _mesh_of(group):
    def read(geo):
        if geo.mesh is None:
            raise NodeError(f"{group.name} gives no mesh (e.g. end it with Grid to Mesh)")
        return meshes.read_mesh(geo.mesh)
    return read


def _link(g, a, b):
    g.links.new(a, b)


def readback_group():
    """Appended after the user's group on a Volume: the active voxels of its `density` grid (tiles voxelized) as
    points with their indices i, j, k, density, and the `views` and `color` grids sampled there."""
    g = bpy.data.node_groups.get(READBACK)
    if g is not None:
        bpy.data.node_groups.remove(g)
    g = bpy.data.node_groups.new(READBACK, "GeometryNodeTree")
    g.is_modifier = True
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = g.nodes
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    def grid(name, kind="FLOAT"):
        n = N.new("GeometryNodeGetNamedGrid")
        n.data_type = kind
        n.inputs["Name"].default_value = name
        n.inputs["Remove"].default_value = False
        _link(g, gi.outputs[0], n.inputs["Volume"])
        return n.outputs["Grid"]

    vox = N.new("GeometryNodeGridVoxelize")
    _link(g, grid("density"), vox.inputs["Grid"])
    g2p = N.new("GeometryNodeGridToPoints")
    _link(g, vox.outputs["Grid"], g2p.inputs["Grid"])
    geo = g2p.outputs["Points"]
    pos = N.new("GeometryNodeInputPosition")
    stores = [("i", "INT", g2p.outputs["X"]), ("j", "INT", g2p.outputs["Y"]), ("k", "INT", g2p.outputs["Z"]),
              ("density", "FLOAT", g2p.outputs["Value"])]
    for name, kind, attr in (("views", "FLOAT", "FLOAT"), ("color", "VECTOR", "FLOAT_VECTOR")):
        smp = N.new("GeometryNodeSampleGrid")
        smp.data_type = kind
        _link(g, grid(name, kind), smp.inputs["Grid"])
        _link(g, pos.outputs[0], smp.inputs["Position"])
        stores.append((name, attr, smp.outputs[0]))
    for name, kind, value in stores:
        st = N.new("GeometryNodeStoreNamedAttribute")
        st.data_type = kind
        st.inputs["Name"].default_value = name
        _link(g, geo, st.inputs["Geometry"])
        _link(g, value, st.inputs["Value"])
        geo = st.outputs["Geometry"]
    _link(g, geo, go.inputs[0])
    return g


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def volume_result(h: dict, a: dict, group_name: str) -> dict:
    """Voxels (ijk, views, rgb, xyz) from the read-back points `a`: density > 0.5 kept, on the input's grid; a
    voxel that was in the input keeps its mean position, a new one sits at its centre."""
    v = float(h["voxel"])
    n = len(a.get("i", ()))
    if n == 0:
        z = np.zeros((0, 3))
        return dict(ijk=z.astype(np.int32), views=np.zeros(0, np.int32), rgb=z.astype(np.uint8),
                    xyz=z.astype(np.float32))
    ijk = np.stack([a["i"], a["j"], a["k"]], 1).astype(np.int64)
    if not np.allclose(a["position"], (ijk + 0.5) * v, atol=0.01 * v):
        raise NodeError(f"{group_name} changed the density grid's voxel size or placement: keep the input's grid "
                        "(e.g. store the result back as 'density' on the input's topology)")
    keep = a["density"] > 0.5
    ijk = ijk[keep]
    views = np.round(a["views"][keep]).astype(np.int32)
    rgb = np.round(linear_to_srgb(a["color"][keep]) * 255).astype(np.uint8)
    xyz = ((ijk + 0.5) * v).astype(np.float32)
    old = volumes.load(h)
    if len(old["keys"]) and len(ijk):
        k = volumes.pack(ijk)
        pos = np.searchsorted(old["keys"], k).clip(0, len(old["keys"]) - 1)
        hit = old["keys"][pos] == k
        xyz[hit] = old["xyz"][old["order"][pos[hit]]]
    return dict(ijk=ijk.astype(np.int32), views=views, rgb=rgb, xyz=xyz)


def _on_type(self, context):
    self.sync_sockets()
    on_change(self, context)


DATA_KEYS = {"POINTS": "points", "SPLATS": "splats", "VOLUME": "volume"}


class SplattingGeometryNodesNode(SplattingNode, bpy.types.Node):
    """Run Points, Splats or a Volume through a Geometry Nodes group (Blender's own nodes: Delete Geometry, Store
    Named Attribute, Object Info, Mesh to SDF Grid, Grid to Mesh, …) and keep the result as the same type, a Mesh
    or Points. Geometry is in the files' coordinates, placed where the Viewer shows it. Baked in Blender"""

    bl_idname = "SplattingGeometryNodesNode"
    bl_label = "Geometry Nodes"
    bl_icon = "GEOMETRY_NODES"

    node_type = "geometry_nodes"
    node_version = 2  # 2: Volume input, Mesh output, mesh vertices in the hash
    in_blender = True
    hashed_props = ("data_type", "output_type")
    inputs_def = (("points", "Points", "points", False), ("splats", "Splats", "splats", False),
                  ("volume", "Volume", "volume", False))
    input_tips = {"points": "The points to run through the group", "splats": "The splats to run through the group",
                  "volume": "The Volume to run through the group (grids density, views, color)"}
    outputs_def = (("points", "Points", "points"), ("splats", "Splats", "splats"), ("volume", "Volume", "volume"),
                   ("mesh", "Mesh", "mesh"))
    output_tips = {"points": "The group's result: a new points file (positions, Col, the remaining attributes)",
                   "splats": "The group's result: a new splats file",
                   "volume": "The group's result: the active voxels of its density grid with density > 0.5, on "
                             "the input's grid (a new voxels file)",
                   "mesh": "The group's mesh with its Col per vertex (a new mesh file)"}

    data_type: bpy.props.EnumProperty(name="Type", items=TYPES, default="POINTS", update=_on_type)
    output_type: bpy.props.EnumProperty(name="Output", items=OUTPUTS, default="SAME", update=_on_type)
    node_group: bpy.props.PointerProperty(
        name="Node Group", type=bpy.types.NodeTree, poll=_poll_group, update=on_change,
        description="The Geometry Nodes group: its Geometry input gets the data, its Geometry output is kept")

    def out_key(self) -> str:
        return {"SAME": DATA_KEYS[self.data_type], "MESH": "mesh", "POINTS": "points"}[self.output_type]

    def sync_sockets(self):
        super().sync_sockets()
        for socks, key in ((self.inputs, self.required()), (self.outputs, self.out_key())):
            for s in socks:
                want = s.identifier == key
                if s.enabled != want:
                    s.enabled = want

    def required(self) -> str:
        return DATA_KEYS[self.data_type]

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
        layout.prop(self, "output_type", text="")
        row = layout.row(align=True)
        row.prop(self, "node_group", text="")
        op = row.operator("splatting.geonodes_new", text="", icon="ADD")
        op.tree, op.node = self.id_data.name, self.name
        op = row.operator_menu_enum("splatting.geonodes_preset", "preset", text="", icon="PRESET")
        op.tree, op.node = self.id_data.name, self.name
        g = self.node_group
        if g is not None:  # the group's inputs, as a Geometry Nodes modifier's panel shows them
            for item in g.interface.items_tree:
                if (item.item_type == "SOCKET" and item.in_out == "INPUT" and hasattr(item, "default_value")
                        and item.socket_type != "NodeSocketGeometry"):
                    layout.prop(item, "default_value", text=item.name)
        if self.output_type == "MESH" and self.last_hash:
            op = layout.operator("splatting.mesh_to_scene", icon="MESH_DATA")
            op.tree, op.node = self.id_data.name, self.name

    def run_in_blender(self, inputs: dict, values: dict, out_dir: Path) -> dict:
        h = inputs[self.required()]
        out_dir = Path(out_dir)
        g = self.node_group
        data = {"POINTS": points_cloud, "SPLATS": splats_cloud, "VOLUME": volume_data}[self.data_type](h)
        groups, key = [g], self.out_key()
        info = {"group": g.name}
        if key == "mesh":
            m = evaluate(data, groups, CO.display(h), _mesh_of(g))
            meshes.write(out_dir / meshes.FILE, m["verts"], m["face_sizes"], m["corner_verts"], m.get("rgb"))
            n = len(m["face_sizes"])
            info["faces"] = f"{n:,} ({len(m['verts']):,} vertices)"
            return dict(outputs={"mesh": dict(type="mesh", file=meshes.FILE, n=n, coords=h.get("coords"))},
                        info=info)
        if key == "volume":
            rb = readback_group()
            try:
                a = evaluate(data, [g, rb], CO.display(h), _points_of(g))
            finally:
                bpy.data.node_groups.remove(rb)
            d = volume_result(h, a, g.name)
            volumes.write(out_dir / "voxels.npz", d)
            n = len(d["ijk"])
            info["voxels"] = f"{n:,} of {h.get('n', 0):,}"
            return dict(outputs={"volume": dict(type="volume", file="voxels.npz", n=n, voxel=h["voxel"],
                                                grids=h.get("grids"), coords=h.get("coords"))}, info=info)
        if key == "points":
            a = evaluate(data, groups, CO.display(h), _points_of(g))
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
            info["points"] = f"{len(xyz):,} of {h.get('n', 0):,}"
            return dict(outputs={"points": handle}, info=info)
        a = evaluate(data, groups, CO.display(h), _points_of(g))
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
        info["Gaussians"] = f"{n:,} of {h.get('n', 0):,}"
        return dict(outputs={"splats": dict(type="splats", file="splats.ply", n=n, coords=h.get("coords"))},
                    info=info)


def _new_group(name: str):
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    g.is_modifier = True
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
    gi.location, go.location = (-800, 0), (600, 0)
    return g, gi, go


def _input(g, name, socket_type, default=None, lo=None, hi=None, tip=""):
    s = g.interface.new_socket(name, in_out="INPUT", socket_type=socket_type)
    s.description = tip
    if default is not None:
        s.default_value = default
    if lo is not None:
        s.min_value = lo
    if hi is not None:
        s.max_value = hi
    return s


def _node(g, idname, x, y, **props):
    n = g.nodes.new(idname)
    n.location = (x, y)
    for k, v in props.items():
        setattr(n, k, v)
    return n


def _density(g, gi, x=-600, y=0):
    n = _node(g, "GeometryNodeGetNamedGrid", x, y)
    n.inputs["Name"].default_value = "density"
    n.inputs["Remove"].default_value = False
    g.links.new(gi.outputs[0], n.inputs["Volume"])
    return n


def _voxel_size(g, get, x=-400, y=-200):
    """The density grid's voxel size: Grid Info → Separate Transform → Separate XYZ, X."""
    info = _node(g, "GeometryNodeGridInfo", x, y)
    g.links.new(get.outputs["Grid"], info.inputs["Grid"])
    sep_t = _node(g, "FunctionNodeSeparateTransform", x + 200, y)
    g.links.new(info.outputs["Transform"], sep_t.inputs["Transform"])
    sep_s = _node(g, "ShaderNodeSeparateXYZ", x + 400, y)
    g.links.new(sep_t.outputs["Scale"], sep_s.inputs[0])
    return sep_s.outputs["X"]


def _deactivate(g, go, get, selection, x=200):
    """Grid Deactivate Voxels on the density grid where `selection` is true, stored back as "density"."""
    off = _node(g, "GeometryNodeGridDeactivateVoxels", x, 0)
    g.links.new(get.outputs["Grid"], off.inputs["Grid"])
    g.links.new(selection, off.inputs["Selection"])
    store = _node(g, "GeometryNodeStoreNamedGrid", x + 200, 0, data_type="FLOAT")
    store.inputs["Name"].default_value = "density"
    g.links.new(get.outputs["Volume"], store.inputs["Volume"])
    g.links.new(off.outputs["Grid"], store.inputs["Grid"])
    go.location = (x + 400, 0)
    g.links.new(store.outputs[0], go.inputs[0])


def _meshes_sdf(g, gi, voxel, x=-400, y=-400):
    """The signed distance to the meshes of the group's Meshes collection (negative inside): Collection Info
    (Relative: in the data's coordinates) → Realize Instances → Mesh to SDF Grid at `voxel`. Overlapping meshes act
    as their union. Returns the Mesh to SDF Grid node (its Band Width stays free) and the sampled distance at each
    element's position."""
    ci = _node(g, "GeometryNodeCollectionInfo", x, y, transform_space="RELATIVE")
    g.links.new(gi.outputs["Meshes"], ci.inputs["Collection"])
    real = _node(g, "GeometryNodeRealizeInstances", x + 200, y)
    g.links.new(ci.outputs[0], real.inputs[0])
    sdf = _node(g, "GeometryNodeMeshToSDFGrid", x + 400, y)
    g.links.new(real.outputs[0], sdf.inputs["Mesh"])
    g.links.new(voxel, sdf.inputs["Voxel Size"])
    pos = _node(g, "GeometryNodeInputPosition", x + 400, y - 200)
    smp = _node(g, "GeometryNodeSampleGrid", x + 600, y)
    g.links.new(sdf.outputs[0], smp.inputs["Grid"])
    g.links.new(pos.outputs[0], smp.inputs["Position"])
    return sdf, smp.outputs[0]


def _math(g, op, a, b=None, x=0, y=0):
    n = _node(g, "ShaderNodeMath", x, y, operation=op)
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            g.links.new(v, n.inputs[i])
    return n.outputs[0]


def _meshes_input(g, keep: bool, what: str):
    _input(g, "Meshes", "NodeSocketCollection",
           tip=f"A collection of closed meshes: {what} inside any of them are " + ("kept" if keep else "removed"))


def preset_inside(keep: bool, data_type: str = "VOLUME"):
    """Keep (or remove) what lies inside the closed meshes of a collection, by the signed distance to them
    (`_meshes_sdf`, negative inside). Volume: voxel centres, the SDF at the Volume's voxel size, Grid Deactivate
    Voxels on the density grid. Points: positions, Delete Geometry. Splats: centres, with a Margin in σ (the
    splat's largest scale): keep = only splats deeper inside than Margin × σ, remove = also splats reaching
    into a mesh by Margin × σ. The SDF's band is widened to the largest Margin × σ (at most 32 voxels; beyond
    it a splat is tested that deep)."""
    title = "Keep Inside Mesh" if keep else "Remove Inside Mesh"
    if data_type == "VOLUME":
        g, gi, go = _new_group(title)
        _meshes_input(g, keep, "voxels with their centre")
        get = _density(g, gi)
        voxel = _voxel_size(g, get)
        _, dist = _meshes_sdf(g, gi, voxel)
        cmp = _node(g, "FunctionNodeCompare", 600, -400, data_type="FLOAT",
                    operation="GREATER_EQUAL" if keep else "LESS_THAN")  # the voxels to deactivate
        g.links.new(dist, cmp.inputs[0])
        cmp.inputs[1].default_value = 0.0
        _deactivate(g, go, get, cmp.outputs[0])
        return g
    splats = data_type == "SPLATS"
    g, gi, go = _new_group(f"{title} ({'Splats' if splats else 'Points'})")
    _meshes_input(g, keep, "splats with their centre" if splats else "points")
    _input(g, "Voxel Size", "NodeSocketFloat", 0.02, 0.0005, 10.0,
           "Grid spacing of the meshes' signed distance, in scene units: elements within about a fifth of it "
           "of a mesh surface may land on either side").subtype = "DISTANCE"
    sdf, dist = _meshes_sdf(g, gi, gi.outputs["Voxel Size"])
    if splats:
        _input(g, "Margin", "NodeSocketFloat", 0.0, 0.0, 10.0,
               "How far a splat must clear the mesh surface, in its own σ (largest scale): 0 = test the centre "
               "only; keep → drop splats sticking out, remove → also drop splats reaching in")
        attr = _node(g, "GeometryNodeInputNamedAttribute", -400, -800, data_type="FLOAT_VECTOR")
        attr.inputs["Name"].default_value = "scale"
        sep = _node(g, "ShaderNodeSeparateXYZ", -200, -800)
        g.links.new(attr.outputs["Attribute"], sep.inputs[0])
        sigma = _math(g, "MAXIMUM", _math(g, "MAXIMUM", sep.outputs[0], sep.outputs[1], 0, -800), sep.outputs[2],
                      200, -800)
        reach = _math(g, "MULTIPLY", sigma, gi.outputs["Margin"], 400, -800)
        # band: the largest reach in voxels + 1, at least Mesh to SDF Grid's 3, at most 32
        stat = _node(g, "GeometryNodeAttributeStatistic", 400, -1000)
        g.links.new(gi.outputs[0], stat.inputs["Geometry"])
        g.links.new(reach, stat.inputs["Attribute"])
        band = _math(g, "ADD", _math(g, "CEIL", _math(g, "DIVIDE", stat.outputs["Max"], gi.outputs["Voxel Size"],
                                                      600, -1000), None, 800, -1000), 1.0, 1000, -1000)
        band = _math(g, "MINIMUM", _math(g, "MAXIMUM", band, 3.0, 1200, -1000), 32.0, 1400, -1000)
        g.links.new(band, sdf.inputs["Band Width"])
        deepest = _math(g, "MULTIPLY", _math(g, "SUBTRACT", band, 1.0, 1600, -1000), gi.outputs["Voxel Size"],
                        1800, -1000)
        reach = _math(g, "MINIMUM", reach, deepest, 1800, -800)
        dist = _math(g, "ADD" if keep else "SUBTRACT", dist, reach, 2000, -400)
    cmp = _node(g, "FunctionNodeCompare", 2200, -200, data_type="FLOAT",
                operation="GREATER_EQUAL" if keep else "LESS_THAN")  # the elements to delete
    g.links.new(dist, cmp.inputs[0])
    cmp.inputs[1].default_value = 0.0
    dele = _node(g, "GeometryNodeDeleteGeometry", 2400, 0, domain="POINT")
    g.links.new(gi.outputs[0], dele.inputs["Geometry"])
    g.links.new(cmp.outputs[0], dele.inputs["Selection"])
    go.location = (2600, 0)
    g.links.new(dele.outputs[0], go.inputs[0])
    return g


def preset_small_blobs():
    """Remove blobs of fewer than Min Voxels voxels. Blobs: every voxel centre gets a ball of radius
    (Gap + 1) × √3/2 + 0.1 voxels (Points to SDF Grid at half the voxel size), so voxels at most Gap empty voxels apart diagonally (a little
    more along the axes) overlap; Grid to Mesh → Mesh Island numbers the merged shapes. Each voxel takes the island
    of its nearest surface vertex, Accumulate Field counts voxels per island, and the density grid deactivates the
    voxels of small islands."""
    g, gi, go = _new_group("Remove Small Blobs")
    _input(g, "Min Voxels", "NodeSocketInt", 20, 1, 1_000_000, "Blobs with fewer voxels are removed")
    _input(g, "Gap", "NodeSocketInt", 1, 0, 10, "Voxels this many empty voxels apart still count as one blob "
                                                 "(0 = touching, also at an edge or corner)")
    get = _density(g, gi)
    voxel = _voxel_size(g, get)
    vox = _node(g, "GeometryNodeGridVoxelize", -400, -400)
    g.links.new(get.outputs["Grid"], vox.inputs["Grid"])
    pts = _node(g, "GeometryNodeGridToPoints", -200, -400)
    g.links.new(vox.outputs["Grid"], pts.inputs["Grid"])
    # radius = ((Gap + 1) × √3/2 + 0.1) × voxel: balls of voxels Gap apart diagonally overlap, not just touch
    add = _node(g, "ShaderNodeMath", -200, -700, operation="ADD")
    g.links.new(gi.outputs["Gap"], add.inputs[0])
    add.inputs[1].default_value = 1.0
    mad = _node(g, "ShaderNodeMath", 0, -700, operation="MULTIPLY_ADD")
    g.links.new(add.outputs[0], mad.inputs[0])
    mad.inputs[1].default_value = 3 ** 0.5 / 2
    mad.inputs[2].default_value = 0.1
    rad = _node(g, "ShaderNodeMath", 200, -700, operation="MULTIPLY")
    g.links.new(mad.outputs[0], rad.inputs[0])
    g.links.new(voxel, rad.inputs[1])
    sdf = _node(g, "GeometryNodePointsToSDFGrid", 400, -500)
    g.links.new(pts.outputs["Points"], sdf.inputs["Points"])
    g.links.new(rad.outputs[0], sdf.inputs["Radius"])
    half = _node(g, "ShaderNodeMath", 200, -900, operation="MULTIPLY")  # at the voxel size, a one-voxel gap
    g.links.new(voxel, half.inputs[0])                                   # between two balls has no sample in it
    half.inputs[1].default_value = 0.5
    g.links.new(half.outputs[0], sdf.inputs["Voxel Size"])
    mesh = _node(g, "GeometryNodeGridToMesh", 600, -500)
    g.links.new(sdf.outputs[0], mesh.inputs["Grid"])
    mesh.inputs["Threshold"].default_value = 0.0
    # Hollows inside a blob get their own inward-facing island: drop islands whose signed volume
    # (Σ area × position · normal / 3) is negative, so voxels beside a hollow take their blob's outer surface.
    island = _node(g, "GeometryNodeInputMeshIsland", 600, -1100)
    vpos = _node(g, "GeometryNodeInputPosition", 600, -900)
    vnor = _node(g, "GeometryNodeInputNormal", 600, -1000)
    dot = _node(g, "ShaderNodeVectorMath", 800, -900, operation="DOT_PRODUCT")
    g.links.new(vpos.outputs[0], dot.inputs[0])
    g.links.new(vnor.outputs["Normal"], dot.inputs[1])
    area = _node(g, "GeometryNodeInputMeshFaceArea", 800, -1100)
    vol = _node(g, "ShaderNodeMath", 1000, -900, operation="MULTIPLY")
    g.links.new(dot.outputs["Value"], vol.inputs[0])
    g.links.new(area.outputs[0], vol.inputs[1])
    vsum = _node(g, "GeometryNodeAccumulateField", 1200, -900, data_type="FLOAT", domain="FACE")
    g.links.new(vol.outputs[0], vsum.inputs["Value"])
    g.links.new(island.outputs["Island Index"], vsum.inputs["Group ID"])
    hollow = _node(g, "FunctionNodeCompare", 1400, -900, data_type="FLOAT", operation="LESS_THAN")
    g.links.new(vsum.outputs["Total"], hollow.inputs[0])
    hollow.inputs[1].default_value = 0.0
    outer = _node(g, "GeometryNodeDeleteGeometry", 800, -500, domain="FACE")
    g.links.new(mesh.outputs["Mesh"], outer.inputs["Geometry"])
    g.links.new(hollow.outputs[0], outer.inputs["Selection"])
    # each voxel: the island of its nearest outer-surface vertex
    near = _node(g, "GeometryNodeSampleNearest", 1000, -600, domain="POINT")
    g.links.new(outer.outputs[0], near.inputs["Geometry"])
    isl = _node(g, "GeometryNodeSampleIndex", 1000, -600, data_type="INT", domain="POINT")
    g.links.new(outer.outputs[0], isl.inputs["Geometry"])
    g.links.new(island.outputs["Island Index"], isl.inputs["Value"])
    g.links.new(near.outputs["Index"], isl.inputs["Index"])
    # voxels per island, stored on the points
    acc = _node(g, "GeometryNodeAccumulateField", 1200, -600, data_type="INT", domain="POINT")
    acc.inputs["Value"].default_value = 1
    g.links.new(isl.outputs[0], acc.inputs["Group ID"])
    size = _node(g, "GeometryNodeStoreNamedAttribute", 1400, -400, data_type="INT", domain="POINT")
    size.inputs["Name"].default_value = "blob_size"
    g.links.new(pts.outputs["Points"], size.inputs["Geometry"])
    g.links.new(acc.outputs["Total"], size.inputs["Value"])
    # back on the grid: each voxel's own point (the nearest one) says its blob's size
    near2 = _node(g, "GeometryNodeSampleNearest", 1600, -300, domain="POINT")
    g.links.new(size.outputs[0], near2.inputs["Geometry"])
    attr = _node(g, "GeometryNodeInputNamedAttribute", 1600, -500, data_type="INT")
    attr.inputs["Name"].default_value = "blob_size"
    got = _node(g, "GeometryNodeSampleIndex", 1800, -300, data_type="INT", domain="POINT")
    g.links.new(size.outputs[0], got.inputs["Geometry"])
    g.links.new(attr.outputs[0], got.inputs["Value"])
    g.links.new(near2.outputs["Index"], got.inputs["Index"])
    cmp = _node(g, "FunctionNodeCompare", 2000, -300, data_type="INT", operation="LESS_THAN")
    g.links.new(got.outputs[0], cmp.inputs[0])
    g.links.new(gi.outputs["Min Voxels"], cmp.inputs[1])
    _deactivate(g, go, get, cmp.outputs[0], x=2200)
    return g


def preset_to_mesh():
    """A surface around the voxels: the density grid grown by Fill Gaps voxels and averaged (Grid Mean, Smoothing
    passes), Grid to Mesh at Threshold, coloured by the nearest voxel's colour (Col)."""
    g, gi, go = _new_group("Volume to Mesh")
    _input(g, "Fill Gaps", "NodeSocketInt", 2, 0, 20, "Voxels the grid grows by before averaging: closes holes and "
                                                      "gaps up to about twice this wide")
    _input(g, "Smoothing", "NodeSocketInt", 2, 0, 20, "Grid Mean passes (3 × 3 × 3 average each): rounder, "
                                                      "softer surfaces")
    _input(g, "Threshold", "NodeSocketFloat", 0.25, 0.01, 0.99, "Density where the surface lies after averaging: "
                                                                "lower = thicker, fewer holes")
    _input(g, "Adaptivity", "NodeSocketFloat", 0.0, 0.0, 1.0, "Fewer faces on flat parts (0 = every voxel)")
    get = _density(g, gi)
    dil = _node(g, "GeometryNodeGridDilateAndErode", -400, 0)
    g.links.new(get.outputs["Grid"], dil.inputs["Grid"])
    g.links.new(gi.outputs["Fill Gaps"], dil.inputs["Steps"])
    mean = _node(g, "GeometryNodeGridMean", -200, 0)
    g.links.new(dil.outputs["Grid"], mean.inputs["Grid"])
    g.links.new(gi.outputs["Smoothing"], mean.inputs["Iterations"])
    g2m = _node(g, "GeometryNodeGridToMesh", 0, 0)
    g.links.new(mean.outputs["Grid"], g2m.inputs["Grid"])
    g.links.new(gi.outputs["Threshold"], g2m.inputs["Threshold"])
    g.links.new(gi.outputs["Adaptivity"], g2m.inputs["Adaptivity"])
    # Colour: the voxels as points carrying their colour; each vertex takes its nearest voxel's.
    vox = _node(g, "GeometryNodeGridVoxelize", -400, -300)
    g.links.new(get.outputs["Grid"], vox.inputs["Grid"])
    g2p = _node(g, "GeometryNodeGridToPoints", -200, -300)
    g.links.new(vox.outputs["Grid"], g2p.inputs["Grid"])
    colg = _node(g, "GeometryNodeGetNamedGrid", -400, -500, data_type="VECTOR")
    colg.inputs["Name"].default_value = "color"
    colg.inputs["Remove"].default_value = False
    g.links.new(gi.outputs[0], colg.inputs["Volume"])
    pos = _node(g, "GeometryNodeInputPosition", -200, -600)
    csmp = _node(g, "GeometryNodeSampleGrid", 0, -500, data_type="VECTOR")
    g.links.new(colg.outputs["Grid"], csmp.inputs["Grid"])
    g.links.new(pos.outputs[0], csmp.inputs["Position"])
    near = _node(g, "GeometryNodeSampleNearest", 200, -300)
    g.links.new(g2p.outputs["Points"], near.inputs["Geometry"])
    idx = _node(g, "GeometryNodeSampleIndex", 400, -400, data_type="FLOAT_VECTOR", domain="POINT")
    g.links.new(g2p.outputs["Points"], idx.inputs["Geometry"])
    g.links.new(csmp.outputs[0], idx.inputs["Value"])
    g.links.new(near.outputs["Index"], idx.inputs["Index"])
    store = _node(g, "GeometryNodeStoreNamedAttribute", 400, 0, data_type="BYTE_COLOR", domain="POINT")
    store.inputs["Name"].default_value = "Col"
    g.links.new(g2m.outputs["Mesh"], store.inputs["Geometry"])
    g.links.new(idx.outputs[0], store.inputs["Value"])
    g.links.new(store.outputs[0], go.inputs[0])
    return g


PRESETS = [("KEEP_INSIDE", "Keep Inside Mesh", "Points, Splats or a Volume (the node's Type) → the same: keep what "
                                               "lies inside the closed meshes of a collection"),
           ("REMOVE_INSIDE", "Remove Inside Mesh", "Points, Splats or a Volume (the node's Type) → the same: remove "
                                                   "what lies inside the closed meshes of a collection"),
           ("SMALL_BLOBS", "Remove Small Blobs", "Volume → Volume: remove blobs of fewer than N voxels"),
           ("TO_MESH", "Volume to Mesh", "Volume → Mesh: a smoothed, coloured surface around the voxels")]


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
        g, gi, go = _new_group(f"{node.name} Geometry")
        gi.location, go.location = (-200, 0), (200, 0)
        g.links.new(gi.outputs[0], go.inputs[0])
        node.node_group = g
        return {"FINISHED"}


class SPLATTING_OT_geonodes_preset(bpy.types.Operator):
    """A ready-made Geometry Nodes group for this node (Blender's own nodes, edit it freely); sets the node's Type
    and Output to match"""

    bl_idname = "splatting.geonodes_preset"
    bl_label = "Geometry Nodes Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset: bpy.props.EnumProperty(name="Preset", items=PRESETS)
    tree: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree)
        node = tree.nodes.get(self.node) if tree else None
        if node is None:
            return {"CANCELLED"}
        node.output_type = "SAME"
        if self.preset in ("KEEP_INSIDE", "REMOVE_INSIDE"):  # for the node's own Type
            node.node_group = preset_inside(self.preset == "KEEP_INSIDE", node.data_type)
            return {"FINISHED"}
        node.data_type = "VOLUME"
        if self.preset == "TO_MESH":
            node.output_type = "MESH"
            node.node_group = preset_to_mesh()
        else:
            node.node_group = preset_small_blobs()
        return {"FINISHED"}


class SPLATTING_OT_mesh_to_scene(bpy.types.Operator):
    """An editable mesh object of this node's baked Mesh in the scene, placed where the Viewer shows it (e.g. to
    clean it up, or to cut a Volume with it)"""

    bl_idname = "splatting.mesh_to_scene"
    bl_label = "Add to Scene"
    bl_options = {"REGISTER", "UNDO"}

    tree: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        from mathutils import Matrix

        from .. import engine, scene3d

        tree = bpy.data.node_groups.get(self.tree)
        r = engine.results(tree).get(self.node) if tree else None
        h = (r.outputs.get("mesh") or {}) if r else {}
        if not h.get("ready"):
            self.report({"WARNING"}, "bake the node first")
            return {"CANCELLED"}
        name = f"{self.node} Mesh"
        mesh = meshes.to_blender(name, h)
        mesh.materials.append(scene3d._points_material())
        obj = bpy.data.objects.new(name, mesh)
        context.scene.collection.objects.link(obj)
        obj.matrix_world = Matrix(CO.display(h).tolist())
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        self.report({"INFO"}, f"added {obj.name}")
        return {"FINISHED"}


CLASSES = [SplattingGeometryNodesNode, SPLATTING_OT_geonodes_new, SPLATTING_OT_geonodes_preset,
           SPLATTING_OT_mesh_to_scene]
