"""Headless check of the Geometry Nodes node (BLENDER_PLAN.md §7 Utility, Geometry Nodes): the presets Keep / Remove
Inside Mesh on a small synthetic voxel shell, on Points and on Splats (two overlapping cutters in a collection, Margin),
Volume to Mesh, the Mesh link in the Viewer, and the group fingerprint following a mesh's vertices.

    blender -b --factory-startup --python tests/blender_geonodes_volume.py -- <work dir>
"""

import shutil
import sys
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import splatting_blender as addon  # noqa: E402
from splatting_blender import engine, meshes, scene3d, volumes  # noqa: E402
from splatting_blender.core import coords as CO  # noqa: E402
from splatting_blender.nodes import geonodes as GN  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
work = Path(args[0]) if args else REPO / "tmp" / "test_geonodes_volume"
FAILED = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILED.append(msg)


if work.exists():
    shutil.rmtree(work)
(work / "in").mkdir(parents=True)
addon.register()

# A hollow box, 2 × 2 × 2 m, one voxel thick (5 cm voxels), 2 % of its voxels missing (holes).
VOX = 0.05
rng = np.random.default_rng(0)
r = np.arange(-20, 20)
I, J, K = np.meshgrid(r, r, r, indexing="ij")
ijk = np.stack([I, J, K], -1).reshape(-1, 3)
shell = ((ijk == -20) | (ijk == 19)).any(1)
ijk = ijk[shell & (rng.random(len(ijk)) > 0.02)].astype(np.int32)
n = len(ijk)
views = rng.integers(1, 20, n).astype(np.int32)
rgb = rng.integers(0, 256, (n, 3)).astype(np.uint8)
xyz = ((ijk + 0.5) * VOX + rng.normal(0, 0.005, (n, 3))).astype(np.float32)
volumes.write(work / "in" / "voxels.npz", dict(ijk=ijk, views=views, rgb=rgb, xyz=xyz))
vol = dict(type="volume", file="voxels.npz", bake_dir=str(work / "in"), n=n, voxel=VOX, ready=True,
           coords=dict(matrix=np.eye(4).tolist(), aligned=True, root="synthetic"))

# The cutting mesh: a cube, off the grid so no voxel centre lies on a face.
bpy.ops.mesh.primitive_cube_add(size=1.23, location=(0.71, 0.07, 0.03))
cube = bpy.context.active_object
cube.name = "Cutter"
cutters = bpy.data.collections.new("Cutters")
cutters.objects.link(cube)
centres = (ijk + 0.5) * VOX
world = centres @ CO.display(vol)[:3, :3].T + CO.display(vol)[:3, 3]
want_inside = (np.abs(world - np.array(cube.location)) < 1.23 / 2).all(1)

tree = bpy.data.node_groups.new("GN Volume", engine.TREE_IDNAME)
node = tree.nodes.new("SplattingGeometryNodesNode")
node.data_type = "VOLUME"
node.sync_sockets()
check([s.identifier for s in node.inputs if s.enabled] == ["volume"]
      and [s.identifier for s in node.outputs if s.enabled] == ["volume"],
      "Type Volume shows the Volume input and output only")

res = {}
for preset in ("KEEP_INSIDE", "REMOVE_INSIDE"):
    bpy.ops.splatting.geonodes_preset(preset=preset, tree=tree.name, node=node.name)
    g = node.node_group
    g.interface.items_tree["Meshes"].default_value = cutters
    out = work / preset
    out.mkdir()
    r_ = node.run_in_blender({"volume": vol}, {}, out)
    h = dict(r_["outputs"]["volume"], bake_dir=str(out))
    d = np.load(out / "voxels.npz")
    res[preset] = (h, d)
    want = want_inside if preset == "KEEP_INSIDE" else ~want_inside
    got = np.zeros(n, bool)
    rows = volumes.lookup(vol, (d["ijk"] + 0.5) * VOX, np.eye(4))
    got[rows[rows >= 0]] = True
    # Mesh to SDF Grid samples the distance at the voxel size, so a centre within about a voxel of the mesh's
    # edges and corners may land either way.
    edge = np.abs(np.abs(world - np.array(cube.location)) - 1.23 / 2).min(1)
    wrong = got != want
    check(wrong.sum() <= 0.002 * n and (edge[wrong] < VOX).all(),
          f"{g.name}: {h['n']} voxels (want {int(want.sum())}), {int(wrong.sum())} differ, all within "
          f"{edge[wrong].max() if wrong.any() else 0:.3f} m of the mesh (voxel {VOX})")
    k = rows.clip(0)
    check(np.allclose(d["xyz"], xyz[k]) and (d["views"] == views[k]).all()
          and np.abs(d["rgb"].astype(int) - rgb[k]).max() <= 1,
          f"{g.name}: positions, view counts and colours carried over "
          f"(colour off by ≤ {np.abs(d['rgb'].astype(int) - rgb[k]).max() if len(k) else 0})")

# Fingerprint: moving one vertex of the cutter changes it.
fp = GN.fingerprint(node.node_group)
cube.data.vertices[0].co.x += 0.01
fp2 = GN.fingerprint(node.node_group)
cube.data.vertices[0].co.x -= 0.01
check(fp != fp2 and GN.fingerprint(node.node_group) == fp, "the group fingerprint follows the mesh's vertices")

# Remove Small Blobs: the shell (with its holes) plus blobs far outside it.
def box(origin, size):
    a = np.stack(np.meshgrid(*[np.arange(s) for s in size], indexing="ij"), -1).reshape(-1, 3)
    return (a + origin).astype(np.int32)


blobs = {"9 voxels": box((40, 0, 0), (3, 3, 1)),
         "30 voxels": box((40, 10, 0), (3, 5, 2)),
         "pair 1 apart": np.array([[40, 20, 0], [42, 20, 0]], np.int32),
         "12 + 12, 1 apart": np.r_[box((40, 30, 0), (3, 4, 1)), box((44, 30, 0), (3, 4, 1))],
         "12 + 12, corner": np.r_[box((40, 40, 0), (3, 4, 1)), box((43, 44, 1), (3, 4, 1))],
         # a 7 × 7 × 7 block with a 3 × 3 × 3 hollow: the hollow's inner surface must not count as a blob
         "hollow block": np.array([v for v in box((40, 50, 0), (7, 7, 7))
                                   if not (np.abs(v - (43, 53, 3)) <= 1).all()], np.int32)}
bijk = np.concatenate([ijk, *blobs.values()])
bn = len(bijk)
(work / "blobs").mkdir()
volumes.write(work / "blobs" / "voxels.npz", dict(ijk=bijk, views=np.ones(bn, np.int32),
                                                    rgb=np.zeros((bn, 3), np.uint8),
                                                    xyz=((bijk + 0.5) * VOX).astype(np.float32)))
bvol = dict(vol, bake_dir=str(work / "blobs"), n=bn)
bpy.ops.splatting.geonodes_preset(preset="SMALL_BLOBS", tree=tree.name, node=node.name)
for gap, gone in ((1, ("9 voxels", "pair 1 apart")), (0, ("9 voxels", "pair 1 apart", "12 + 12, 1 apart"))):
    node.node_group.interface.items_tree["Gap"].default_value = gap
    out = work / f"BLOBS_{gap}"
    out.mkdir()
    r_ = node.run_in_blender({"volume": bvol}, {}, out)
    got = {tuple(v) for v in np.load(out / "voxels.npz")["ijk"]}
    kept = {k: sum(tuple(v) in got for v in b) for k, b in blobs.items()}
    shell_kept = sum(tuple(v) in got for v in ijk)
    check(shell_kept == n and all((kept[k] == 0) == (k in gone) for k in blobs)
          and all(kept[k] in (0, len(b)) for k, b in blobs.items()),
          f"Remove Small Blobs, Gap {gap}: shell {shell_kept}/{n}, blobs kept {kept}")

# Volume to Mesh: a closed, coloured surface around the shell despite the holes.
bpy.ops.splatting.geonodes_preset(preset="TO_MESH", tree=tree.name, node=node.name)
node.sync_sockets()
check(node.output_type == "MESH" and [s.identifier for s in node.outputs if s.enabled] == ["mesh"],
      "Volume to Mesh sets Output Mesh")
out = work / "TO_MESH"
out.mkdir()
r_ = node.run_in_blender({"volume": vol}, {}, out)
mh = dict(r_["outputs"]["mesh"], bake_dir=str(out), ready=True)
m = meshes.load(mh)
verts = m["verts"]
corners = m["corner_verts"]
starts = np.r_[0, np.cumsum(m["face_sizes"])[:-1]]
nxt = np.arange(len(corners)) + 1
ends = starts + m["face_sizes"]
nxt[ends - 1] = starts  # each face's last corner wraps to its first
edges = np.sort(np.stack([corners, corners[nxt]], 1), 1)
_u, cnt = np.unique(edges, axis=0, return_counts=True)
dist = np.abs(np.abs(verts) - 1.0).min(1)  # distance to the nearest face plane of the 2 m box
check(len(m["face_sizes"]) > 1000 and (cnt == 2).all() and np.percentile(dist, 99) < 3 * VOX,
      f"Volume to Mesh: {len(m['face_sizes'])} faces, {int((cnt != 2).sum())} open edges, "
      f"99 % of vertices within {np.percentile(dist, 99):.3f} m of the box")
check("rgb" in m and len(m["rgb"]) == len(verts) and m["rgb"].std() > 20, "the mesh carries the voxels' colours")
obj = scene3d.show_mesh("Viewer: mesh", mh)
check(obj.type == "MESH" and len(obj.data.polygons) == len(m["face_sizes"]) and "Col" in obj.data.attributes,
      f"the Viewer shows the Mesh ({len(obj.data.polygons)} faces)")

# The Viewer's Volume: one voxel nearly opaque (density from the voxel size), in its own colours.
vobj = scene3d.show_volume("Viewer: volume", vol)
check(abs(vobj["splatting_density"] - scene3d.VOXEL_DEPTH / VOX) < 1e-6
      and vobj.data.display.density == scene3d.SOLID_FACTOR * scene3d.VOXEL_DEPTH / VOX
      and vobj.data.materials[0].get("splatting_version") == scene3d.VOLUME_MATERIAL_VERSION,
      f"the Viewer's Volume: density {vobj['splatting_density']:.0f} per unit, Solid {vobj.data.display.density:.0f}")

# Points still pass through (the bridge's first use): an empty group keeps every point, colour and attribute.
np.savez(work / "in" / "points.npz", xyz=xyz, rgb=rgb, views=views)
pts = dict(type="points", file="points.npz", bake_dir=str(work / "in"), n=n, ready=True, coords=vol["coords"])
node.data_type, node.output_type = "POINTS", "SAME"
bpy.ops.splatting.geonodes_new(tree=tree.name, node=node.name)
out = work / "POINTS"
out.mkdir()
r_ = node.run_in_blender({"points": pts}, {}, out)
z = np.load(out / "points.npz")
check(r_["outputs"]["points"]["n"] == n and np.allclose(z["xyz"], xyz) and (z["rgb"] == rgb).all()
      and (z["views"] == views).all(), f"Points through an empty group: {r_['outputs']['points']['n']} of {n}")

# Keep / Remove Inside Mesh on Points and Splats: two overlapping cutters (their union), test positions.
bpy.ops.mesh.primitive_cube_add(size=0.83, location=(-0.41, 0.33, -0.07))
cube2 = bpy.context.active_object
cutters.objects.link(cube2)
P = rng.uniform(-1.2, 1.2, (20000, 3)).astype(np.float32)
pw = P @ CO.display(vol)[:3, :3].T + CO.display(vol)[:3, 3]
sd = np.minimum(*[np.abs(pw - np.array(c.location)).max(1) - c.dimensions[0] / 2 for c in (cube, cube2)])
inside = sd < 0  # sd: Chebyshev distance to the union (exact sign; ≤ the true distance outside)
np.savez(work / "in" / "test_points.npz", xyz=P, rgb=rng.integers(0, 256, (len(P), 3)).astype(np.uint8))
tp = dict(pts, file="test_points.npz", n=len(P))
SIG = rng.uniform(0.005, 0.06, (len(P), 3)).astype(np.float32)
q = rng.normal(size=(len(P), 4)).astype(np.float32)
GN.splat_files.write(work / "in" / "splats.ply", P, rng.normal(size=(len(P), 3)), np.zeros((len(P), 3, 3)),
                     rng.uniform(0.1, 1, len(P)), SIG, q / np.linalg.norm(q, axis=1, keepdims=True))
ts = dict(type="splats", file="splats.ply", bake_dir=str(work / "in"), n=len(P), ready=True, coords=vol["coords"])
VS = 0.02
for dtype, data, key in (("POINTS", tp, "points"), ("SPLATS", ts, "splats")):
    node.data_type = dtype
    for preset in ("KEEP_INSIDE", "REMOVE_INSIDE"):
        bpy.ops.splatting.geonodes_preset(preset=preset, tree=tree.name, node=node.name)
        g = node.node_group
        check(node.data_type == dtype and node.output_type == "SAME", f"{g.name} keeps the node's Type {dtype}")
        g.interface.items_tree["Meshes"].default_value = cutters
        g.interface.items_tree["Voxel Size"].default_value = VS
        for margin in ((0.0, 2.0) if dtype == "SPLATS" else (0.0,)):
            if dtype == "SPLATS":
                g.interface.items_tree["Margin"].default_value = margin
            out = work / f"{dtype}_{preset}_{margin}"
            out.mkdir()
            r_ = node.run_in_blender({key: data}, {}, out)
            if dtype == "POINTS":
                got_xyz = np.load(out / "points.npz")["xyz"]
            else:
                got_xyz = GN.splat_files.read(out / "splats.ply")["position"]
            reach = margin * SIG.max(1)
            want = sd < -reach if preset == "KEEP_INSIDE" else sd >= reach
            kept = np.zeros(len(P), bool)
            idx = {tuple(v) for v in np.round(got_xyz, 5)}
            kept = np.array([tuple(v) in idx for v in np.round(P, 5)])
            wrong = kept != want
            # sd is exact only in sign: near edges the true distance is larger, so allow ≈ a voxel there
            border = np.abs(np.abs(sd) - reach) < 1.5 * VS
            check(wrong.sum() <= 0.01 * len(P) and border[wrong].all(),
                  f"{g.name}, Margin {margin}: kept {int(kept.sum())} (want {int(want.sum())}), "
                  f"{int(wrong.sum())} differ, all near the surface: {bool(border[wrong].all())}")

# Fingerprint: moving a cutter in the collection changes it.
fp = GN.fingerprint(node.node_group)
cube2.location.x += 0.01
bpy.context.view_layer.update()  # matrix_world follows location only after an update
check(GN.fingerprint(node.node_group) != fp, "the group fingerprint follows the collection's objects")

print("FAILED:" if FAILED else "ALL PASSED", *FAILED, sep="\n  ")
sys.exit(1 if FAILED else 0)
