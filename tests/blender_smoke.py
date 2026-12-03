"""Headless end-to-end test of the bake engine (milestone 1) inside Blender.

    blender -b --factory-startup --python tests/blender_smoke.py -- <work dir> <media file or folder>

Builds Media → Frame Scores → Pick Frames → Combine Frames (+ the Media's photos) → Viewer in a
.blend saved in <work dir>, bakes it, then checks hashing (stale after a setting change, upstream bake reused),
Arrays through the math nodes, orphan detection, cancel and errors.
"""

import shutil
import sys
import time
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import splatting_blender as addon  # noqa: E402
from splatting_blender import engine, operators, runtime  # noqa: E402
from splatting_blender.core.bakes import BakeStore  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
work, media = Path(args[0]), args[1]
FAILED = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILED.append(msg)


def states(tree):
    res = engine.results(tree)
    return {n.name: res[n.name].state for n in tree.nodes}


if work.exists():
    shutil.rmtree(work)
work.mkdir(parents=True)
addon.register()
bpy.ops.wm.save_as_mainfile(filepath=str(work / "scene.blend"))

tree = operators.build_frames_tree("Test", media, folder=Path(media).is_dir())
r = engine.results(tree)
print({k: (v.state, v.error) for k, v in r.items()}, flush=True)
check(r["Media"].state == "ready", "Media evaluates")
check(r["Frame Scores"].state == "missing", "Frame Scores starts missing")
check(r["Pick Frames"].state == "missing" and not r["Pick Frames"].info, "Pick Frames starts missing, no count yet")
check(r["Combine Frames"].state == "waiting", "Combine Frames waits for Pick Frames")
for k, v in r["Media"].info.items():
    print("   media:", k, v)

# Bake the end of the chain: Frame Scores must bake first, then Pick Frames.
t0 = time.time()
queued = engine.bake(tree, "Pick Frames")
check(queued == ["Frame Scores", "Pick Frames"], f"bake plan {queued}")
runtime.run_until_idle(timeout=1800)
print(f"baked in {time.time() - t0:.0f}s", flush=True)
for j in engine.JOBS.jobs:
    print("   job", j.label, j.state, j.error, f"{j.finished - j.started:.1f}s")
s = states(tree)
check(s["Frame Scores"] == "baked" and s["Pick Frames"] == "baked" and s["Combine Frames"] == "ready",
      f"states after bake {s}")
r = engine.results(tree)
for k, v in r["Pick Frames"].info.items():
    print("   picked:", k, v)
picked_info = dict(r["Pick Frames"].info)
frames = r["Pick Frames"].outputs["frames"]
n_frames = sum(len(c["names"]) for c in frames["captures"])
first = frames["captures"][0]
check(n_frames > 0 and (Path(frames["bake_dir"]) / first["dir"] / first["names"][0]).is_file(), f"{n_frames} frames on disk")
picked = sum(int(v.split(" of ")[0]) for v in r["Pick Frames"].info.values())
check(picked == n_frames, f"written {n_frames} == counted {picked}")
check(tree.nodes["Pick Frames"].last_hash == r["Pick Frames"].hash, "last_hash recorded")
combined = r["Combine Frames"].outputs["frames"]
photos = r["Media"].outputs["photos"]["captures"]
check(len(combined["captures"]) == len(frames["captures"]) + len(photos), f"Combine Frames joins {len(frames['captures'])} video + {len(photos)} photo captures")
check(all((Path(c["dir"]) / c["names"][0]).is_file() for c in combined["captures"] if c["names"]), "combined frames resolve to files")
sharp = r["Frame Scores"].outputs["sharpness"]
check(sharp["type"] == "array" and sharp["domain"] == r["Frame Scores"].outputs["frames"]["hash"], "Sharpness is an Array on Video Frames")
check((work / "history.jsonl").is_file(), "history.jsonl written")

# Viewer shows a frame in a Blender image.
from splatting_blender.nodes.viewer import OVERLAY as V_OVERLAY, refresh  # noqa: E402

viewer = tree.nodes["Viewer"]
viewer.index = 3
viewer.index = 3
label = refresh(viewer)
img = bpy.data.images.get("Splatting Viewer")
check(img is not None and img.size[0] > 0, f"viewer shows {label} ({tuple(img.size) if img else None})")
viewer.show_attributes = True
text = " | ".join(V_OVERLAY["lines"])
check(text.startswith(label) and "time " in text and "video frame" in text, f"video frame attributes: {text}")
viewer.show_attributes = False
check(not V_OVERLAY["lines"], "attributes off: no overlay")

# Change a Pick Frames setting: Pick Frames becomes stale with a live count, Frame Scores stays baked.
fps_socket = tree.nodes["Pick Frames"].inputs["fps"]
old_scores_hash = r["Frame Scores"].hash
old_write_hash = r["Pick Frames"].hash
fps_socket.default_value = 2.0
s = states(tree)
check(s["Pick Frames"] == "stale" and s["Frame Scores"] == "baked", f"stale after fps change {s}")
live = engine.results(tree)["Pick Frames"].info
check(live and not any(picked_info[k].startswith(v) for k, v in live.items()), f"live count while stale: {live}")
check(engine.results(tree)["Frame Scores"].hash == old_scores_hash, "upstream hash unchanged")
queued = engine.bake(tree, "Pick Frames")
check(queued == ["Pick Frames"], f"only Pick Frames re-bakes: {queued}")
runtime.run_until_idle(timeout=900)
check(states(tree)["Pick Frames"] == "baked", "re-baked")
n2 = sum(len(c["names"]) for c in engine.results(tree)["Pick Frames"].outputs["frames"]["captures"])
check(0 < n2 < n_frames, f"fewer frames at 2 fps: {n2} < {n_frames}")

# Nothing references the 5 fps bake at 2 fps: it is an orphan.
orphans = BakeStore(work).orphans(engine.referenced_bakes())
check([o["name"] for o in orphans] == [old_write_hash], f"orphans {[o['name'] for o in orphans]}")

# Setting 5 fps again finds the 5 fps bake (no re-bake needed).
fps_socket.default_value = 5.0
check(states(tree)["Pick Frames"] == "baked", "5 fps bake reused when settings match it again")

# The same 5 fps from utility nodes (Value 2.5 × 2 via Math) hashes like the typed number: still baked.
value = tree.nodes.new("SplattingValueNode")
value.value = 2.5
math_node = tree.nodes.new("SplattingMathNode")
math_node.operation = "MULTIPLY"
math_node.inputs["b"].default_value = 2.0
tree.links.new(value.outputs["value"], math_node.inputs["a"])
link = tree.links.new(math_node.outputs["value"], fps_socket)
tree.update()
r = engine.results(tree)
check(r["Math"].outputs["value"]["value"] == 5.0, f"math 2.5 × 2 = {r['Math'].outputs['value'].get('value')}")
check(r["Pick Frames"].values["fps"] == 5.0 and r["Pick Frames"].state == "baked", "linked fps 5 reuses the bake")
value.value = 1.5
check(engine.results(tree)["Pick Frames"].state == "stale", "changing the driving Value makes the bake stale")
check(not next(s for s in math_node.inputs if s.identifier == "c").enabled, "Math hides its unused third input")
tree.links.remove(link)
math_node.inputs["a"].default_value = 1.0
check(engine.results(tree)["Pick Frames"].values["fps"] == 5.0, "unlinked socket uses its typed value again")

# Arrays: the blur test built from nodes (Rolling Median → × blur ratio → Compare) gives exactly the
# notebooks' picks; math on an Array is an Array on the same frames; an Array can't drive a single number.
from splatting_blender.core import arrays as A  # noqa: E402
from splatting_blender.core.frames import sample_sharpest  # noqa: E402
from splatting_blender.nodes.frames import load_times  # noqa: E402

pick = tree.nodes["Pick Frames"]
r = engine.results(tree)
vf = r["Frame Scores"].outputs["frames"]
c0 = vf["captures"][0]
_, want = sample_sharpest(load_times(vf, c0), A.by_id(sharp)[c0["id"]], 5.0, 0.6, 31)
check(picked_info[c0["id"]].startswith(f"{len(want)} of "), f"node-built blur test = sample_sharpest ({len(want)} frames)")
sel = r["Sharp Enough"].outputs["value"]
check(sel.get("dtype") == "bool" and sel["domain"] == sharp["domain"], "Compare on Arrays gives a boolean Array on Video Frames")
check(r["Rolling Median"].outputs["value"]["domain"] == sharp["domain"], "Rolling Median keeps the domain")
ratio = tree.nodes["Blur Ratio"]
ratio.inputs["b"].default_value = 1.0
r = engine.results(tree)
check(r["Pick Frames"].state == "stale" and not r["Pick Frames"].info[c0["id"]].startswith(f"{len(want)} of "),
      f"blur ratio 1.0 changes the live count: {r['Pick Frames'].info[c0['id']]}")
ratio.inputs["b"].default_value = 0.6
red = tree.links.new(tree.nodes["Rolling Median"].outputs["value"], pick.inputs["fps"])
tree.update()
check(not red.is_valid, "an Array socket into a number setting is a red link")
tree.links.remove(red)
bad_link = tree.links.new(tree.nodes["Blur Ratio"].outputs["value"], pick.inputs["fps"])
tree.update()
r = engine.results(tree)
check(r["Pick Frames"].state == "error" and "single number" in r["Pick Frames"].error, f"math carrying an Array into a number setting: {r['Pick Frames'].error}")
tree.links.remove(bad_link)
tree.update()
check(states(tree)["Pick Frames"] == "baked", "back to 5 fps / 0.6: bake reused")

# Transform Frames on all captures (video frames + photos): written sizes are the predicted ones.
from splatting_blender.core.frames import transformed_size  # noqa: E402


def image_size(path):
    img = bpy.data.images.load(str(path), check_existing=False)
    size = tuple(img.size)
    bpy.data.images.remove(img)
    return size


tf = tree.nodes.new("SplattingTransformFramesNode")
tree.links.new(tree.nodes["Combine Frames"].outputs["frames"], tf.inputs["frames"])
tf.rotate = "CW90"
tf.flip_x = True
tf.inputs["crop_left"].default_value = 0.1
tf.inputs["scale"].default_value = 0.5
check(states(tree)[tf.name] == "missing", f"Transform Frames waits for a bake: {states(tree)[tf.name]}")
engine.bake(tree, tf.name)
runtime.run_until_idle(timeout=900)
r = engine.results(tree)
check(r[tf.name].state == "baked", f"Transform Frames baked: {r[tf.name].state} {r[tf.name].error}")
if r[tf.name].state == "baked":
    tout = r[tf.name].outputs["frames"]
    s_tf = tf.hashed_settings(r[tf.name].values)
    for src_c, out_c in zip(r["Combine Frames"].outputs["frames"]["captures"], tout["captures"]):
        src = image_size(Path(src_c["dir"]) / src_c["names"][0])
        got = image_size(Path(tout["bake_dir"]) / out_c["dir"] / out_c["names"][0])
        # Pixels as stored, EXIF orientation ignored (as COLMAP and Blender's loader read them).
        check(got == transformed_size(*src, s_tf) == (out_c["width"], out_c["height"]),
              f"{out_c['id']}: {src} → {got}, {len(out_c['names'])} of {len(src_c['names'])} frames")

# Lossless frames: PNG is its own bake; back to JPEG finds the JPEG bake again (its hash is unchanged).
pick.image_format = "PNG"
check(states(tree)["Pick Frames"] == "stale" and not next(s for s in pick.inputs if s.identifier == "jpeg_quality").enabled,
      "PNG: Pick Frames stale, JPEG Quality hidden")
pick.image_format = "JPEG"
check(states(tree)["Pick Frames"] == "baked" and next(s for s in pick.inputs if s.identifier == "jpeg_quality").enabled, "back to JPEG: bake reused")

# Detect EXIF on the photos → Transform Frames (PNG) keeps the EXIF focal in step → Attach Intrinsics From EXIF.
de = tree.nodes.new("SplattingDetectExifNode")
tree.links.new(tree.nodes["Media"].outputs["photos"], de.inputs["frames"])
tf2 = tree.nodes.new("SplattingTransformFramesNode")
tf2.rotate, tf2.image_format = "CW90", "PNG"
tf2.inputs["scale"].default_value = 0.5
tree.links.new(de.outputs["frames"], tf2.inputs["frames"])
ai2 = tree.nodes.new("SplattingAttachIntrinsicsNode")
ai2.focal_source = "EXIF"
tree.links.new(tf2.outputs["frames"], ai2.inputs["frames"])
check(engine.bake(tree, tf2.name) == [de.name, tf2.name], "EXIF → Transform bake plan")
runtime.run_until_idle(timeout=600)
r = engine.results(tree)
check(r[de.name].state == "baked" and r[tf2.name].state == "baked", f"EXIF and PNG transform baked: {r[de.name].error} {r[tf2.name].error}")
if r[tf2.name].state == "baked":
    print("   exif:", r[de.name].info, flush=True)
    e_in = r[de.name].outputs["frames"]["captures"][0]["exif"]
    c_out = r[tf2.name].outputs["frames"]["captures"][0]
    check(0.6 < e_in.get("focal_factor", 0) < 0.75, f"EXIF focal {e_in}")
    check(c_out["names"][0].endswith(".png") and (Path(r[tf2.name].outputs["frames"]["bake_dir"]) / c_out["dir"] / c_out["names"][0]).is_file(), "PNG frames written")
    check(abs(c_out["exif"]["focal_factor"] - e_in["focal_factor"]) < 1e-3 and c_out["exif"]["width"] == c_out["width"],
          f"rotate + half size keep the focal share: {c_out['exif']}")
    check("(EXIF)" in next(iter(r[ai2.name].info.values())), f"From EXIF: {r[ai2.name].info}")
    # Detect EXIF after Transform Frames reads the EXIF Transform wrote into its files: same focal share.
    de2 = tree.nodes.new("SplattingDetectExifNode")
    tree.links.new(tf2.outputs["frames"], de2.inputs["frames"])
    engine.bake(tree, de2.name)
    runtime.run_until_idle(timeout=300)
    r2 = engine.results(tree)[de2.name]
    e_after = r2.outputs["frames"]["captures"][0].get("exif", {}) if r2.state == "baked" else {}
    check(abs(e_after.get("focal_factor", 0) - e_in["focal_factor"]) < 1e-3 and e_after.get("width") == 1500,
          f"EXIF read back after Transform: {r2.state} {r2.error} {e_after}")
    from splatting_blender.nodes import viewer as V0  # noqa: E402

    v_exif = tree.nodes.new("SplattingViewerNode")
    tree.links.new(ai2.outputs["frames"], v_exif.inputs["data"])
    v_exif.show_attributes = True
    V0.refresh(v_exif)
    text = " | ".join(V0.OVERLAY["lines"])
    check("EXIF: make samsung" in text and "Intrinsics: model OPENCV" in text and "1500×2000" in text,
          f"frame attributes overlay: {text}")

# Resize Frames: the 4000×3000 photos to 1080×1920, crop to fill, orientation matched → 1920×1080; the EXIF
# focal share survives (only the height is cut).
from splatting_blender.core.frames import resize_geometry  # noqa: E402

rs = tree.nodes.new("SplattingResizeFramesNode")
rs.mode = "SIZE"
check(not next(s for s in rs.inputs if s.identifier == "long_side").enabled
      and next(s for s in rs.inputs if s.identifier == "width").enabled, "Size mode shows Width/Height only")
tree.links.new(de.outputs["frames"], rs.inputs["frames"])
next(s for s in rs.inputs if s.identifier == "width").default_value = 1080
next(s for s in rs.inputs if s.identifier == "height").default_value = 1920
engine.bake(tree, rs.name)
runtime.run_until_idle(timeout=600)
r = engine.results(tree)
check(r[rs.name].state == "baked", f"Resize Frames baked: {r[rs.name].state} {r[rs.name].error}")
if r[rs.name].state == "baked":
    rout = r[rs.name].outputs["frames"]
    c_in, c_out = r[de.name].outputs["frames"]["captures"][0], rout["captures"][0]
    got = image_size(Path(rout["bake_dir"]) / c_out["dir"] / c_out["names"][0])
    want = resize_geometry(c_in["width"], c_in["height"], rs.hashed_settings(r[rs.name].values))[2][2:]
    check(got == want == (c_out["width"], c_out["height"]) == (1920, 1080), f"resized {got}, predicted {want}")
    check(abs(c_out["exif"]["focal_factor"] - c_in["exif"]["focal_factor"]) < 1e-3,
          f"crop to fill keeps the focal share: {c_in['exif']} → {c_out['exif']}")

# A Viewer with two Arrays draws one plot with both stacked.
from splatting_blender.nodes import viewer as V  # noqa: E402

# A baked Array alone in a session that hasn't shown anything yet (no viewer temp folder): the plot is drawn.
import shutil  # noqa: E402

shutil.rmtree(Path(bpy.app.tempdir or ".") / "splatting_viewer", ignore_errors=True)
v1 = tree.nodes.new("SplattingViewerNode")
tree.links.new(tree.nodes["Frame Scores"].outputs["sharpness"], v1.inputs["data"])
try:
    status = V.refresh(v1)
except OSError as e:
    status = f"error: {e}"
t0 = time.time()
while V.poll_plots() and time.time() - t0 < 60:
    time.sleep(0.2)
check(not status.startswith("error") and V.plot_status() is None, f"plot of one baked Array, no temp folder yet: {status} {V.plot_status()}")
tree.nodes.remove(v1)

v2 = tree.nodes.new("SplattingViewerNode")
tree.links.new(tree.nodes["Frame Scores"].outputs["sharpness"], v2.inputs["data"])
tree.links.new(tree.nodes["Sharp Enough"].outputs["value"], v2.inputs["data"])
its = V.all_items(V.sources(v2))
check(len(its) == 1 and its[0][1] == "plot" and len(its[0][2]) == 2, f"two Arrays → one stacked plot: {its[:1]}")
V.refresh(v2)
t0 = time.time()
while V.poll_plots() and time.time() - t0 < 60:
    time.sleep(0.2)
img = bpy.data.images.get("Splatting Viewer")
check(img is not None and "plot_" in img.filepath and img.size[1] > 300, f"stacked plot shown: {tuple(img.size) if img else None}")

# Sparse reconstruction: Attach Intrinsics → Features → Match → Global Mapper → Viewer (3D objects).
import os  # noqa: E402

from splatting_blender import scene3d  # noqa: E402
from splatting_blender.operators import add_sparse  # noqa: E402

sp = add_sparse(tree)
sp["Attach Intrinsics"].inputs["focal_factor"].default_value = 0.7
r = engine.results(tree)
check(r["Attach Intrinsics"].state == "ready" and r["Features"].state == "missing", "sparse chain evaluates")
print("   features preview:", r["Features"].info, flush=True)
queued = engine.bake(tree, "Mapper")
check(queued == ["Features", "Match", "Mapper"], f"sparse bake plan {queued}")
t0 = time.time()
runtime.run_until_idle(timeout=3600)
print(f"sparse model in {time.time() - t0:.0f}s", flush=True)
for j in engine.JOBS.jobs[-3:]:
    print("   job", j.label, j.state, j.error, f"{(j.finished or time.time()) - (j.started or time.time()):.1f}s")
r = engine.results(tree)
s = {k: r[k].state for k in ("Features", "Match", "Mapper", "Model Viewer")}
check(s == {"Features": "baked", "Match": "baked", "Mapper": "baked", "Model Viewer": "ready"}, f"sparse states {s}")
for node_name in ("Features", "Match", "Mapper"):
    for k, v in r[node_name].info.items():
        print(f"   {node_name}: {k}: {v}")
if s["Mapper"] == "baked":
    cams, pts = r["Mapper"].outputs["cameras"], r["Mapper"].outputs["points"]
    check(cams["n"] > 0.8 * n_frames and pts["n"] > 1000, f"model: {cams['n']} frames, {pts['n']} points")
    feat_dir = Path(r["Features"].outputs["database"]["bake_dir"])
    link = feat_dir / "images" / r["Features"].outputs["database"]["captures"][0]["id"]
    linked = link.is_junction() or link.is_symlink()
    check(linked or len(list(link.iterdir())) == len(frames["captures"][0]["names"]),
          f"Features {'links' if linked else 'copies (no links on this drive)'} the frame folders: {link}")
    match_dir = Path(r["Match"].outputs["database"]["bake_dir"])
    check(os.path.getmtime(match_dir / "database.db") <= os.path.getmtime(match_dir / "result.json"),
          "the mapper leaves Match's database unchanged")
    names = scene3d.show("Model Viewer", V.sources(tree.nodes["Model Viewer"]))
    objs = [bpy.data.objects.get(n) for n in names]
    check(len(objs) == 2 and all(objs), f"model viewer objects {names}")
    pc = next((o for o in objs if o and o.type == "POINTCLOUD"), None)
    check(pc is not None and len(pc.data.points) == pts["n"], "point cloud has every point")
    frusta = next((o for o in objs if o and o.type == "MESH"), None)
    check(frusta is not None and len(frusta.data.vertices) == 5 * cams["n"], "one frustum per frame")
    v3 = tree.nodes.new("SplattingViewerNode")
    tree.links.new(tree.nodes["Match"].outputs["database"], v3.inputs["data"])
    label = V.refresh(v3)
    img = bpy.data.images.get("Splatting Viewer")
    check(label == "matches" and img is not None and "matches.png" in img.filepath, f"match plot shown: {label}")
    # Point Attributes → Compare (error ≤ 1 px) → Filter Points → Viewer: only the kept points; Not → Filter Points →
    # Set Point Colour shows the removed ones as their own cloud, in one colour;
    # Point Attributes on the filtered points gives the same errors for the kept points.
    import numpy as np

    pm = tree.nodes.new("SplattingPointAttributesNode")
    tree.links.new(tree.nodes["Mapper"].outputs["points"], pm.inputs["points"])
    dc = tree.nodes.new("SplattingDistanceToCamerasNode")
    tree.links.new(tree.nodes["Mapper"].outputs["points"], dc.inputs["points"])
    tree.links.new(tree.nodes["Mapper"].outputs["cameras"], dc.inputs["cameras"])
    r = engine.results(tree)
    check(r[pm.name].state == "ready", f"Point Attributes ready at once: {r[pm.name].state} {r[pm.name].error} {r[pm.name].info}")
    if r[pm.name].state == "ready":
        err = r[pm.name].outputs["error"]
        e = A.load(err)[0]
        ang = A.load(r[pm.name].outputs["angle"])[0]
        views = A.load(r[pm.name].outputs["views"])[0]
        z = scene3d.load_npz(pts)
        check(len(e) == pts["n"] and err["domain"] == pts["hash"] and (views >= 2).all() and (ang >= 0).all()
              and (ang > 0).mean() > 0.9 and len(z["track"]) == int(views.sum()) and np.allclose(e, z["error"]),
              f"attributes of the mapper's points: {r[pm.name].info}")
        out = A.load(r[dc.name].outputs["outside"])[0] if r[dc.name].state == "ready" else np.zeros(0)
        b0, b1 = np.percentile(scene3d.load_npz(cams)["C"], [1, 99], axis=0)
        want_out = np.linalg.norm(np.maximum(np.maximum(b0 - z["xyz"], z["xyz"] - b1), 0), axis=1)
        check(len(out) == pts["n"] and np.allclose(out, want_out, atol=1e-5),
              f"distance to cameras: {r[dc.name].state} {r[dc.name].error} {r[dc.name].info}")
        cmp_ = tree.nodes.new("SplattingCompareNode")
        cmp_.operation = "LESS_EQUAL"
        tree.links.new(pm.outputs["error"], next(s for s in cmp_.inputs if s.identifier == "a"))
        next(s for s in cmp_.inputs if s.identifier == "b").default_value = 1.0
        fp = tree.nodes.new("SplattingFilterPointsNode")
        tree.links.new(tree.nodes["Mapper"].outputs["points"], fp.inputs["points"])
        tree.links.new(cmp_.outputs["value"], fp.inputs["selection"])
        r = engine.results(tree)
        want = int((e <= 1.0).sum())
        fout = r[fp.name].outputs.get("points", {})
        check(r[fp.name].state == "ready" and fout.get("n") == want, f"Filter Points keeps {fout.get('n')} of {len(e)} (want {want}): {r[fp.name].error}")
        vf = tree.nodes.new("SplattingViewerNode")
        tree.links.new(fp.outputs["points"], vf.inputs["data"])
        tree.links.new(pm.outputs["angle"], vf.inputs["data"])
        vf.colour_by_array = True
        V.refresh(vf)
        clouds = lambda: {o.name: o for o in bpy.data.objects if o.name.startswith(f"{vf.name}: ") and o.type == "POINTCLOUD"}  # noqa: E731
        obj = next(iter(clouds().values()), None)
        check(obj is not None and len(obj.data.points) == want
              and any(a.name.endswith("Triangulation Angle") for a in obj.data.attributes),
              f"viewer: {len(obj.data.points) if obj else None} points (want {want}), attributes "
              f"{[a.name for a in obj.data.attributes] if obj else None}")
        inv = tree.nodes.new("SplattingBooleanMathNode")
        inv.operation = "NOT"
        tree.links.new(cmp_.outputs["value"], next(s for s in inv.inputs if s.identifier == "a"))
        fp_out = tree.nodes.new("SplattingFilterPointsNode")
        tree.links.new(tree.nodes["Mapper"].outputs["points"], fp_out.inputs["points"])
        tree.links.new(inv.outputs["value"], fp_out.inputs["selection"])
        paint = tree.nodes.new("SplattingSetPointColourNode")
        next(s for s in paint.inputs if s.identifier == "colour").default_value = (1.0, 0.0, 0.0)
        tree.links.new(fp_out.outputs["points"], paint.inputs["points"])
        tree.links.new(paint.outputs["points"], vf.inputs["data"])
        vf.colour_by_array = False
        V.refresh(vf)
        red = next((o for n, o in clouds().items() if paint.name in n), None)
        col = np.zeros(len(red.data.points) * 4, np.float32) if red else np.zeros(4)
        if red:
            red.data.attributes["Col"].data.foreach_get("color_srgb", col)
        check(red is not None and len(red.data.points) == len(e) - want and np.allclose(col.reshape(-1, 4)[:, :3], [1, 0, 0], atol=0.01)
              and len(clouds()) == 2, f"removed points as their own red cloud: {list(clouds())}")
        # A refresh puts objects moved or hidden by hand back where the Viewer shows them, data kept.
        if red:
            m0, data0 = red.matrix_world.copy(), red.data
            red.location.x += 5
            red.hide_viewport = True
            V.refresh(vf)
            check(all(abs(a - b) < 1e-6 for ra, rb in zip(red.matrix_world, m0) for a, b in zip(ra, rb)),
                  "a moved viewer object goes back on refresh")
            check(not red.hide_viewport and red.data == data0, "shown again, same data")
        r = engine.results(tree)
        check(r[paint.name].state == "ready" and r[fp_out.name].outputs["points"]["n"] == len(e) - want,
              f"Set Point Colour: {r[paint.name].state} {r[paint.name].error}")
        # A Selection measured before a repaint still fits the repainted points.
        paint2 = tree.nodes.new("SplattingSetPointColourNode")
        tree.links.new(tree.nodes["Mapper"].outputs["points"], paint2.inputs["points"])
        fp_paint = tree.nodes.new("SplattingFilterPointsNode")
        tree.links.new(paint2.outputs["points"], fp_paint.inputs["points"])
        tree.links.new(cmp_.outputs["value"], fp_paint.inputs["selection"])
        r = engine.results(tree)
        check(r[fp_paint.name].state == "ready" and r[fp_paint.name].outputs["points"]["n"] == want
              and r[fp_paint.name].outputs["points"].get("colour"),
              f"filter after a repaint: {r[fp_paint.name].state} {r[fp_paint.name].error}")
        # Vectors: Combine XYZ (error, 0.5, 0) → vector Array → Set Point Colour → Viewer colours; Separate XYZ and
        # Vector Math give the components back; a number node refuses vectors.
        def sk(n, ident, out=False):
            return next(s for s in (n.outputs if out else n.inputs) if s.identifier == ident)

        cxyz = tree.nodes.new("SplattingCombineXYZNode")
        tree.links.new(pm.outputs["error"], sk(cxyz, "x"))
        sk(cxyz, "y").default_value = 0.5
        sxyz = tree.nodes.new("SplattingSeparateXYZNode")
        tree.links.new(sk(cxyz, "vector", True), sk(sxyz, "vector"))
        vlen = tree.nodes.new("SplattingVectorMathNode")
        vlen.operation = "LENGTH"
        sk(vlen, "a").default_value = (3.0, 4.0, 0.0)
        vdot = tree.nodes.new("SplattingVectorMathNode")
        vdot.operation = "DOT_PRODUCT"
        tree.links.new(sk(cxyz, "vector", True), sk(vdot, "a"))
        sk(vdot, "b").default_value = (1.0, 2.0, 0.0)
        bad = tree.nodes.new("SplattingMathNode")
        tree.links.new(sk(cxyz, "vector", True), sk(bad, "a"))
        r = engine.results(tree)
        vec = r[cxyz.name].outputs["vector"]
        va = A.load(vec)[0] if A.is_array(vec) else np.zeros((0, 3))
        check(vec.get("dtype") == "vector" and va.shape == (len(e), 3) and np.allclose(va[:, 0], e) and np.allclose(va[:, 1], 0.5),
              f"Combine XYZ: {vec.get('dtype')} {va.shape} {r[cxyz.name].error}")
        sx = r[sxyz.name].outputs["x"]
        check(A.is_array(sx) and np.allclose(A.load(sx)[0], e) and r[sxyz.name].outputs["y"].get("dtype") == "float",
              f"Separate XYZ: {r[sxyz.name].error}")
        check(r[vlen.name].outputs["value"].get("value") == 5.0 and not sk(vlen, "vector", True).enabled,
              f"Vector Math Length: {r[vlen.name].outputs['value']}")
        check(np.allclose(A.load(r[vdot.name].outputs["value"])[0], e + 1.0), f"Vector Math Dot per element: {r[vdot.name].error}")
        check(r[bad.name].state == "error" and "vector" in r[bad.name].error, f"Math refuses vectors: {r[bad.name].state} {r[bad.name].error}")
        tree.nodes.remove(bad)
        # Array Statistic: single numbers over the Array, per group as an Array, per component for vectors.
        st = tree.nodes.new("SplattingArrayStatisticNode")
        tree.links.new(pm.outputs["error"], sk(st, "array"))
        sk(st, "percentile").default_value = 50.0
        div = tree.nodes.new("SplattingMathNode")
        div.operation = "DIVIDE"
        tree.links.new(pm.outputs["error"], sk(div, "a"))
        tree.links.new(sk(st, "max", True), sk(div, "b"))
        r = engine.results(tree)
        o = r[st.name].outputs
        check(r[st.name].state == "ready" and abs(o["max"]["value"] - float(e.max())) < 1e-9
              and abs(o["percentile"]["value"] - float(np.median(e))) < 1e-9 and abs(o["mean"]["value"] - float(e.mean())) < 1e-9
              and not sk(st, "v_max", True).enabled, f"Array Statistic: {r[st.name].error} {o.get('max')}")
        dv = r[div.name].outputs["value"]
        check(A.is_array(dv) and abs(float(A.load(dv)[0].max()) - 1.0) < 1e-9, f"error ÷ its Max peaks at 1: {r[div.name].error}")
        st.per_group = True
        r = engine.results(tree)
        pg = r[st.name].outputs["max"]
        check(A.is_array(pg) and pg["domain"] == err["domain"] and np.allclose(A.load(pg)[0], e.max()),
              f"Per Group: an Array on the same points: {r[st.name].error}")
        st.per_group = False
        st.data_type = "VECTOR"
        r = engine.results(tree)
        check(r[st.name].state == "error" and "Float" in r[st.name].error, f"wrong Data Type: {r[st.name].error}")
        # Float Curve: Blender's curve widget on a hidden helper tree; identity by default, edits picked up by the
        # timer's poll (the hash changes), Factor, Extend Extrapolated; deleting the node removes its helper.
        from splatting_blender.nodes import curves as CU  # noqa: E402

        st.data_type, st.per_group = "FLOAT", False
        fc = tree.nodes.new("SplattingFloatCurveNode")
        tree.links.new(div.outputs["value"], sk(fc, "value"))
        helper_name = fc.curve_tree.name if fc.curve_tree else None
        r = engine.results(tree)
        x = A.load(r[div.name].outputs["value"])[0]
        y = A.load(r[fc.name].outputs["value"])[0] if A.is_array(r[fc.name].outputs.get("value")) else np.zeros(0)
        check(helper_name and helper_name.startswith(".Splatting Curve") and np.allclose(y, x, atol=1e-3),
              f"Float Curve: identity by default ({helper_name}) {r[fc.name].error}")
        h0 = r[fc.name].hash
        CU.poll_curves()
        mp = CU._helper(fc).mapping
        mp.curves[0].points[1].location = (1.0, 0.5)
        mp.update()
        check(CU.poll_curves() and not CU.poll_curves(), "a curve edit is seen once by the timer poll")
        engine.touch()
        r = engine.results(tree)
        y = A.load(r[fc.name].outputs["value"])[0]
        check(r[fc.name].hash != h0 and np.allclose(y, 0.5 * x, atol=2e-3), f"edited curve: {float(np.abs(y - 0.5 * x).max()):.4f}")
        tree.links.remove(next(iter(sk(fc, "value").links)))
        sk(fc, "value").default_value = 0.5
        sk(fc, "factor").default_value = 0.5
        engine.touch()
        r = engine.results(tree)
        check(abs(r[fc.name].outputs["value"]["value"] - (0.5 * 0.5 + 0.5 * 0.25)) < 2e-3, f"Factor 0.5: {r[fc.name].outputs['value']}")
        mp.extend = "EXTRAPOLATED"
        sk(fc, "value").default_value = 2.0
        sk(fc, "factor").default_value = 1.0
        engine.touch()
        r = engine.results(tree)
        check(abs(r[fc.name].outputs["value"]["value"] - 1.0) < 5e-3, f"Extend Extrapolated: {r[fc.name].outputs['value']}")
        tree.nodes.remove(fc)
        check(helper_name not in bpy.data.node_groups, "deleting a Float Curve removes its curve tree")
        stv = tree.nodes.new("SplattingArrayStatisticNode")
        stv.data_type = "VECTOR"
        tree.links.new(sk(cxyz, "vector", True), sk(stv, "array"))
        r = engine.results(tree)
        vm = r[stv.name].outputs["v_mean"].get("value", [0, 0, 0])
        check(abs(vm[0] - float(e.mean())) < 1e-9 and abs(vm[1] - 0.5) < 1e-9 and sk(stv, "v_mean", True).enabled
              and not sk(stv, "mean", True).enabled, f"vector statistic per component: {vm} {r[stv.name].error}")
        paint3 = tree.nodes.new("SplattingSetPointColourNode")
        tree.links.new(tree.nodes["Mapper"].outputs["points"], paint3.inputs["points"])
        tree.links.new(sk(cxyz, "vector", True), sk(paint3, "colour"))
        fp3 = tree.nodes.new("SplattingFilterPointsNode")  # a filter after the repaint keeps each point's colour
        tree.links.new(paint3.outputs["points"], fp3.inputs["points"])
        tree.links.new(cmp_.outputs["value"], fp3.inputs["selection"])
        v3d = tree.nodes.new("SplattingViewerNode")
        tree.links.new(fp3.outputs["points"], v3d.inputs["data"])
        V.refresh(v3d)
        o3 = next((o for o in bpy.data.objects if o.name.startswith(f"{v3d.name}: ") and o.type == "POINTCLOUD"), None)
        c3 = np.zeros(len(o3.data.points) * 4, np.float32) if o3 else np.zeros(4)
        if o3:
            o3.data.attributes["Col"].data.foreach_get("color_srgb", c3)
        c3 = c3.reshape(-1, 4)
        kept_e = e[e <= 1.0]
        check(o3 is not None and len(c3) == want and np.allclose(c3[:, 0], np.clip(kept_e, 0, 1), atol=0.01)
              and np.allclose(c3[:, 1], 0.5, atol=0.01), f"points coloured by a vector Array, filtered after: {r[paint3.name].error if o3 is None else len(c3)}")

        pm2 = tree.nodes.new("SplattingPointAttributesNode")
        tree.links.new(fp.outputs["points"], pm2.inputs["points"])
        r = engine.results(tree)
        e2 = A.load(r[pm2.name].outputs["error"])[0] if r[pm2.name].state == "ready" else np.zeros(0)
        check(len(e2) == want and np.allclose(e2, e[e <= 1.0]) and r[pm2.name].outputs["error"]["domain"] == r[fp.name].outputs["points"]["hash"],
              f"attributes of the filtered points: {r[pm2.name].state} {r[pm2.name].error}")
        dc2 = tree.nodes.new("SplattingDistanceToCamerasNode")
        tree.links.new(fp.outputs["points"], dc2.inputs["points"])
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], dc2.inputs["cameras"])
        r = engine.results(tree)
        o2 = A.load(r[dc2.name].outputs["outside"])[0] if r[dc2.name].state == "ready" else np.zeros(0)
        check(len(o2) == want and np.allclose(o2, out[e <= 1.0]), f"distance of the filtered points: {r[dc2.name].error}")

        # Find Lost Cameras: Jump per capture group, Points Seen from the tracks (filtered Points count kept ones).
        fl = tree.nodes.new("SplattingFindLostCamerasNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], fl.inputs["cameras"])
        tree.links.new(tree.nodes["Mapper"].outputs["points"], fl.inputs["points"])
        r = engine.results(tree)
        ok = r[fl.name].state == "ready"
        jump = A.load(r[fl.name].outputs["jump"]) if ok else []
        seen = A.load(r[fl.name].outputs["seen"]) if ok else []
        check(ok and sum(len(a) for a in jump) == cams["n"] and r[fl.name].outputs["jump"]["domain"] == cams["hash"]
              and sum(int(a.sum()) for a in seen) == int(views.sum()) and float(np.median(np.concatenate(jump))) < 0.1,
              f"lost cameras: {r[fl.name].state} {r[fl.name].error} {r[fl.name].info}")
        tree.links.new(fp.outputs["points"], fl.inputs["points"])
        r = engine.results(tree)
        seen2 = A.load(r[fl.name].outputs["seen"]) if r[fl.name].state == "ready" else []
        check(sum(int(a.sum()) for a in seen2) == int(views[e <= 1.0].sum()), f"points seen of the filtered points: {r[fl.name].error}")

        # Register Images: drop the frames Jump > 0.05 marks, register them again with the kept poses fixed.
        from splatting_blender.core import coords as CO

        gt = tree.nodes.new("SplattingCompareNode")
        gt.operation = "GREATER_THAN"
        tree.links.new(fl.outputs["jump"], sk(gt, "a"))
        sk(gt, "b").default_value = 0.05
        ri = tree.nodes.new("SplattingRegisterImagesNode")
        tree.links.new(tree.nodes["Match"].outputs["database"], ri.inputs["database"])
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], ri.inputs["cameras"])
        tree.links.new(tree.nodes["Mapper"].outputs["points"], ri.inputs["points"])
        tree.links.new(sk(gt, "value", True), ri.inputs["selection"])
        n_drop = int(sum(int((a > 0.05).sum()) for a in jump))
        engine.bake(tree, ri.name)
        runtime.run_until_idle(timeout=1800)
        r = engine.results(tree)
        rc = r[ri.name].outputs.get("cameras", {})
        check(r[ri.name].state == "baked" and rc.get("n", 0) >= cams["n"] - n_drop and n_drop > 0,
              f"register images ({n_drop} dropped): {r[ri.name].state} {r[ri.name].error} {r[ri.name].info}")
        if r[ri.name].state == "baked":
            z0, z1 = scene3d.load_npz(cams), scene3d.load_npz(rc)
            i0 = {str(nm): k for k, nm in enumerate(z0["names"])}
            dropped = set(str(nm) for a, (_c, s0, e0) in zip(jump, __import__("splatting_blender.core.sfm", fromlist=["x"]).capture_groups(z0["names"]))
                          for nm, v in zip(z0["names"][s0:e0], a) if v > 0.05)
            kept = [(k, i0[str(nm)]) for k, nm in enumerate(z1["names"]) if str(nm) in i0 and str(nm) not in dropped]
            moved = max(float(np.abs(z1["C"][a] - z0["C"][b]).max()) for a, b in kept)
            check(len(kept) >= cams["n"] - n_drop - 1 and moved < 1e-9, f"kept frames keep their poses (max move {moved:.2e})")

        # Pick Cameras (typed frames) → Register Images, Only Remove: those frames leave, nothing else moves.
        pc = tree.nodes.new("SplattingPickCamerasNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], pc.inputs["cameras"])
        pc.frames = "0-2, 5"
        rm = tree.nodes.new("SplattingRegisterImagesNode")
        rm.remove_only = True
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], rm.inputs["cameras"])
        tree.links.new(pc.outputs["selection"], rm.inputs["selection"])
        engine.bake(tree, rm.name)
        runtime.run_until_idle(timeout=600)
        r = engine.results(tree)
        rr = r[rm.name].outputs.get("cameras", {})
        check(r[pc.name].state == "ready" and r[rm.name].state == "baked" and rr.get("n") == cams["n"] - 4,
              f"pick 4 frames + only remove: {r[pc.name].info} {r[rm.name].state} {r[rm.name].error} {r[rm.name].info}")
        if rr.get("n"):
            z0, z2 = scene3d.load_npz(cams), scene3d.load_npz(rr)
            gone = {str(z0["names"][k]) for k in (0, 1, 2, 5)}
            check(not gone & {str(nm) for nm in z2["names"]}, "the picked frames are gone")
        pc.frames = "0, x"
        check(engine.results(tree)[pc.name].state == "error", "Pick Cameras rejects a bad frame list")

        # Select Cameras: every 3rd frame (instant mask); the Viewer shows those; a bake keeps only those.
        scs = tree.nodes.new("SplattingSelectCamerasNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], scs.inputs["cameras"])
        sk(scs, "every").default_value = 3
        r = engine.results(tree)
        sc_out = r[scs.name].outputs.get("cameras", {})
        z0 = scene3d.load_npz(cams)
        want = sum(len(range(0, e - s, 3)) for _c, s, e in __import__("splatting_blender.core.sfm", fromlist=["x"]).capture_groups(z0["names"]))
        check(r[scs.name].state == "ready" and sc_out.get("n") == want and len(scene3d.load_npz(sc_out)["names"]) == want,
              f"select every 3rd: {r[scs.name].state} {r[scs.name].error} {r[scs.name].info} want {want}")
        vsc = tree.nodes.new("SplattingViewerNode")
        tree.links.new(scs.outputs["cameras"], vsc.inputs["data"])
        V.refresh(vsc)
        fr = [o for o in bpy.data.objects if o.name.startswith(f"{vsc.name}: ") and o.type == "MESH"]
        check(len(fr) == 1 and len(fr[0].data.vertices) == 5 * want, f"viewer shows {want} selected frustums")
        bas = tree.nodes.new("SplattingBundleAdjustNode")
        bas.refine_poses = False
        tree.links.new(scs.outputs["cameras"], bas.inputs["cameras"])
        engine.bake(tree, bas.name)
        runtime.run_until_idle(timeout=900)
        r = engine.results(tree)
        check(r[bas.name].state == "baked" and r[bas.name].outputs["cameras"]["n"] == want,
              f"bake on selected cameras keeps {want} frames: {r[bas.name].state} {r[bas.name].error} {r[bas.name].info}")

        # Triangulate (poses fixed) and Bundle Adjust (gauge fixed) on the mapper's model.
        tr = tree.nodes.new("SplattingTriangulateNode")
        tree.links.new(tree.nodes["Match"].outputs["database"], tr.inputs["database"])
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], tr.inputs["cameras"])
        ba = tree.nodes.new("SplattingBundleAdjustNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], ba.inputs["cameras"])
        tree.links.new(tree.nodes["Mapper"].outputs["points"], ba.inputs["points"])
        for nd in (tr, ba):
            engine.bake(tree, nd.name)
            runtime.run_until_idle(timeout=1800)
        r = engine.results(tree)
        z0 = scene3d.load_npz(cams)
        for nd in (tr, ba):
            oc, op = r[nd.name].outputs.get("cameras", {}), r[nd.name].outputs.get("points", {})
            ok = r[nd.name].state == "baked" and oc.get("n") == cams["n"] and op.get("n", 0) > 1000
            moved = float("nan")
            if ok:
                z1 = scene3d.load_npz(oc)
                ok = list(map(str, z1["names"])) == list(map(str, z0["names"]))
                moved = float(np.median(np.linalg.norm(z1["C"] - z0["C"], axis=1)))
                ok = ok and (moved < 1e-9 if nd is tr else moved < 0.01 * scene3d.spread(z0["C"]))
            check(ok, f"{nd.bl_label}: {r[nd.name].state} {r[nd.name].error} {r[nd.name].info} median move {moved:.2e}")

        # Detect Markers → Scale (printed size) → Align (a marker); Distance to Cameras follows the scale.
        dm = tree.nodes.new("SplattingDetectMarkersNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], dm.inputs["cameras"])
        engine.bake(tree, dm.name)
        runtime.run_until_idle(timeout=900)
        r = engine.results(tree)
        mk = r[dm.name].outputs.get("markers", {})
        check(r[dm.name].state == "baked" and mk.get("n", 0) >= 1, f"markers: {r[dm.name].state} {r[dm.name].error} {r[dm.name].info}")
        if mk.get("n"):
            mz = scene3d.load_npz(mk)
            sc = tree.nodes.new("SplattingScaleNode")
            for sid in ("cameras", "points"):
                tree.links.new(tree.nodes["Mapper"].outputs[sid], sc.inputs[sid])
            tree.links.new(dm.outputs["markers"], sc.inputs["markers"])
            sk(sc, "marker_size").default_value = 0.07
            al = tree.nodes.new("SplattingAlignNode")
            al.mode = "MARKERS"
            al.marker_ids = str(int(mz["ids"][0]))
            for sid in ("cameras", "points"):
                tree.links.new(sc.outputs[sid], al.inputs[sid])
            tree.links.new(dm.outputs["markers"], al.inputs["markers"])
            dc3 = tree.nodes.new("SplattingDistanceToCamerasNode")
            tree.links.new(sc.outputs["points"], dc3.inputs["points"])
            tree.links.new(sc.outputs["cameras"], dc3.inputs["cameras"])
            r = engine.results(tree)
            ms = CO.matrix(r[sc.name].outputs.get("cameras", {})) if r[sc.name].state == "ready" else np.eye(4)
            side = float(np.mean(np.linalg.norm(mz["corners"] - np.roll(mz["corners"], -1, axis=1), axis=2))) * CO.scale_of(ms)
            check(r[sc.name].state == "ready" and abs(side - 0.07) < 1e-9, f"scale: marker side {side * 1000:.3f} mm {r[sc.name].error} {r[sc.name].info}")
            o3 = A.load(r[dc3.name].outputs["outside"])[0] if r[dc3.name].state == "ready" else np.zeros(0)
            check(np.allclose(o3, out * CO.scale_of(ms)), f"distance in scaled units: {r[dc3.name].error}")
            ac = r[al.name].outputs.get("cameras", {})
            ma = CO.display(ac) if r[al.name].state == "ready" else np.eye(4)
            q = np.c_[mz["corners"][0], np.ones(4)] @ ma.T
            normal = np.cross(q[1, :3] - q[0, :3], q[0, :3] - q[3, :3])
            check(r[al.name].state == "ready" and ac["coords"]["aligned"] and np.allclose(q[:, :3].mean(0), 0, atol=1e-9)
                  and np.allclose(q[:, 2], 0, atol=0.005) and normal[2] > 0
                  and abs(CO.scale_of(ma) - CO.scale_of(ms)) < 1e-9 and r[al.name].outputs["points"]["aliases"],
                  f"align on marker #{al.marker_ids}: {r[al.name].error} {r[al.name].info} corners {q[:, :3].round(4).tolist()}")
            vm = tree.nodes.new("SplattingViewerNode")
            tree.links.new(dm.outputs["markers"], vm.inputs["data"])
            V.refresh(vm)
            mobjs = [o for o in bpy.data.objects if o.name.startswith(f"{vm.name}: ")]
            check(any(o.type == "MESH" and len(o.data.polygons) == 4 * mk["n"] for o in mobjs)  # 4 corner brackets
                  and sum(o.type == "FONT" for o in mobjs) == mk["n"], f"viewer shows the markers: {[o.name for o in mobjs]}")

        # Align on an Empty: Place Empty puts it at the upright guess; its origin becomes (0, 0, 0); moving it re-aligns.
        ae = tree.nodes.new("SplattingAlignNode")
        for sid in ("cameras", "points"):
            tree.links.new(tree.nodes["Mapper"].outputs[sid], ae.inputs[sid])
        engine.results(tree)
        bpy.ops.splatting.place_empty(tree=tree.name, node=ae.name)
        r = engine.results(tree)
        emp = ae.target
        ok = emp is not None and r[ae.name].state == "ready"
        h1 = r[ae.name].hash
        pz = scene3d.load_npz(pts)["xyz"].astype(np.float64)
        md = CO.display(r[ae.name].outputs["points"]) if ok else np.eye(4)
        zs = (np.c_[pz, np.ones(len(pz))] @ md.T)[:, 2]
        check(ok and abs(np.percentile(zs, 2)) < 1e-6, f"place empty: floor at z = 0 ({np.percentile(zs, 2) if ok else None}) {r[ae.name].error}")
        if ok:
            emp.location += emp.matrix_world.to_3x3().normalized() @ __import__("mathutils").Vector((0, 0, 1))  # 1 up its own z
            bpy.context.view_layer.update()
            on_dg = __import__("splatting_blender.nodes.cameras", fromlist=["x"]).on_depsgraph_update
            engine.touch()
            r = engine.results(tree)
            md2 = CO.display(r[ae.name].outputs["points"])
            zs2 = (np.c_[pz, np.ones(len(pz))] @ md2.T)[:, 2]
            check(r[ae.name].hash != h1 and abs(np.percentile(zs2, 2) + 1.0) < 1e-6 and callable(on_dg),
                  f"moving the Empty re-aligns: floor at {np.percentile(zs2, 2):.4f}")

    # Freeing Features removes its links, never the frames they point to.
    first_frame = Path(frames["bake_dir"]) / frames["captures"][0]["dir"] / frames["captures"][0]["names"][0]
    engine.free(tree, "Features")
    check(not feat_dir.exists() and first_frame.is_file(), "free Features keeps the linked frames")

# Cancel a running bake: partial folder stays, state is not baked.
fps_socket.default_value = 3.0
engine.bake(tree, "Pick Frames")
runtime.step()
t0 = time.time()
while states(tree)["Pick Frames"] != "running" and time.time() - t0 < 30:
    time.sleep(0.2)
    runtime.step()
time.sleep(2)
runtime.step()
engine.JOBS.cancel((tree.name, "Pick Frames"))
runtime.step()
r = engine.results(tree)
check(r["Pick Frames"].state in ("stale", "missing") and r["Pick Frames"].resumable, f"cancelled: {r['Pick Frames'].state}")
engine.free(tree, "Pick Frames")
check(not engine.results(tree)["Pick Frames"].resumable, "free removes the partial folder")

# Errors: a missing file is reported on the node, downstream waits.
tree.nodes["Media"].source = "FILE"
tree.nodes["Media"].filepath = str(work / "nope.mp4")
r = engine.results(tree)
check(r["Media"].state == "error" and "not found" in r["Media"].error, f"missing file error: {r['Media'].error}")
check(r["Frame Scores"].state == "error", f"downstream of an error: {r['Frame Scores'].state} {r['Frame Scores'].error}")

# Incompatible link is flagged invalid.
bad = tree.links.new(tree.nodes["Media"].outputs["videos"], tree.nodes["Pick Frames"].inputs["frames"])
tree.update()
check(not bad.is_valid, "Media Videos → Pick Frames' Video Frames link is invalid")

addon.unregister()
print("RESULT:", "OK" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}", flush=True)
sys.exit(1 if FAILED else 0)
