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


T_START = time.time()


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + f"[{time.time() - T_START:4.0f}s] " + msg, flush=True)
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

# A plumbing test, not a quality one: 2 fps (≈ 60 frames) keeps every per-frame step short.
tree.nodes["Pick Frames"].inputs["fps"].default_value = 2.0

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
# Capture Selection and Index take Frames and Video Frames too (one generic Data input).
from splatting_blender.core import arrays as A0  # noqa: E402
cs_f = tree.nodes.new("SplattingCaptureSelectionNode")
tree.links.new(tree.nodes["Combine Frames"].outputs["frames"], cs_f.inputs["data"])
ix_v = tree.nodes.new("SplattingIndexNode")
tree.links.new(tree.nodes["Frame Scores"].outputs["frames"], ix_v.inputs["data"])
engine.results(tree)
cap_ids = [c["id"] for c in combined["captures"]]
check([v for v, _l in cs_f.choice_items("captures")] == cap_ids, f"capture dropdown on Frames: {cs_f.choice_items('captures')}")
cs_f.captures = cap_ids[-1]
r = engine.results(tree)
sel_f = r[cs_f.name].outputs.get("selection", {})
want_f = len(combined["captures"][-1]["names"])
check(sel_f.get("domain") == combined["hash"] and sum(int(v.sum()) for v in A0.load(sel_f)) == want_f,
      f"capture selection on Frames: {r[cs_f.name].state} {r[cs_f.name].error} {r[cs_f.name].info} want {want_f}")
vf = r["Frame Scores"].outputs["frames"]
ci = r[ix_v.name].outputs.get("capture_index", {})
check(ci.get("domain") == vf["hash"] and [int(v[-1]) + 1 for v in A0.load(ci)] == [c["n"] for c in vf["captures"]],
      f"index on Video Frames: {r[ix_v.name].state} {r[ix_v.name].error} {r[ix_v.name].info}")
# Filter Frames: the picked capture only (files still resolve), every 2nd frame per capture, a Boolean false = empty.
ff = tree.nodes.new("SplattingFilterFramesNode")
tree.links.new(tree.nodes["Combine Frames"].outputs["frames"], ff.inputs["frames"])
tree.links.new(cs_f.outputs["selection"], ff.inputs["selection"])
r = engine.results(tree)
ffo = r[ff.name].outputs.get("frames", {})
check(r[ff.name].state == "ready" and [c["id"] for c in ffo.get("captures", [])] == [cap_ids[-1]] and ffo.get("n") == want_f
      and all((Path(c["dir"]) / c["names"][0]).is_file() for c in ffo["captures"]),
      f"filter frames to one capture: {r[ff.name].state} {r[ff.name].error} {r[ff.name].info}")
from splatting_blender.nodes.points import add_every_nth  # noqa: E402
before_nth = {n.name for n in tree.nodes}
tree.links.new(add_every_nth(tree, tree.nodes["Combine Frames"].outputs["frames"], 2), ff.inputs["selection"])
r = engine.results(tree)
ffo = r[ff.name].outputs.get("frames", {})
want2 = sum((len(c["names"]) + 1) // 2 for c in combined["captures"])
same = all(c2["names"] == c["names"][::2] and c2.get("times", [])[:3] == c.get("times", [])[::2][:3]
           for c, c2 in zip(combined["captures"], ffo.get("captures", [])))
check(r[ff.name].state == "ready" and ffo.get("n") == want2 and same,
      f"filter frames every 2nd: {r[ff.name].state} {r[ff.name].error} {r[ff.name].info} want {want2}")
bf = tree.nodes.new("SplattingBooleanNode")
tree.links.new(bf.outputs["value"], ff.inputs["selection"])
r = engine.results(tree)
ffo = r[ff.name].outputs.get("frames", {})
check(r[ff.name].state == "ready" and ffo.get("n") == 0 and ffo.get("captures") == [],
      f"filter frames with Boolean False: an empty set: {r[ff.name].state} {r[ff.name].error} {r[ff.name].info}")
for nd in [n for n in tree.nodes if n.name not in before_nth]:
    tree.nodes.remove(nd)
for nd in (cs_f, ix_v, ff):
    tree.nodes.remove(nd)
# An Index saved with typed inputs (Cameras / Views / Points) keeps its link on the Data input.
ix_old = tree.nodes.new("SplattingIndexNode")
from splatting_blender.sockets import idname as _sock_idname  # noqa: E402
s_old = ix_old.inputs.new(_sock_idname("frames"), "Frames", identifier="views")
tree.links.new(tree.nodes["Combine Frames"].outputs["frames"], s_old)
ix_old.sync_sockets()
check([s.identifier for s in ix_old.inputs] == ["data"] and ix_old.inputs["data"].links
      and ix_old.inputs["data"].links[0].from_node.name == "Combine Frames", "old Index inputs move to Data")
tree.nodes.remove(ix_old)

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
fps_socket.default_value = 1.0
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
check(0 < n2 < n_frames, f"fewer frames at 1 fps: {n2} < {n_frames}")

# Nothing references the 2 fps bake at 1 fps: it is an orphan.
orphans = BakeStore(work).orphans(engine.referenced_bakes())
check([o["name"] for o in orphans] == [old_write_hash], f"orphans {[o['name'] for o in orphans]}")

# Setting 2 fps again finds the 2 fps bake (no re-bake needed).
fps_socket.default_value = 2.0
check(states(tree)["Pick Frames"] == "baked", "2 fps bake reused when settings match it again")

# The same 2 fps from utility nodes (Value 1 × 2 via Math) hashes like the typed number: still baked.
value = tree.nodes.new("SplattingValueNode")
value.value = 1.0
math_node = tree.nodes.new("SplattingMathNode")
math_node.operation = "MULTIPLY"
math_node.inputs["b"].default_value = 2.0
tree.links.new(value.outputs["value"], math_node.inputs["a"])
link = tree.links.new(math_node.outputs["value"], fps_socket)
tree.update()
r = engine.results(tree)
check(r["Math"].outputs["value"]["value"] == 2.0, f"math 1 × 2 = {r['Math'].outputs['value'].get('value')}")
check(r["Pick Frames"].values["fps"] == 2.0 and r["Pick Frames"].state == "baked", "linked fps 2 reuses the bake")
value.value = 1.5
check(engine.results(tree)["Pick Frames"].state == "stale", "changing the driving Value makes the bake stale")
check(not next(s for s in math_node.inputs if s.identifier == "c").enabled, "Math hides its unused third input")
tree.links.remove(link)
math_node.inputs["a"].default_value = 1.0
check(engine.results(tree)["Pick Frames"].values["fps"] == 2.0, "unlinked socket uses its typed value again")

# Arrays: the blur test built from nodes (Rolling Median → × blur ratio → Compare) gives exactly the
# notebooks' picks; math on an Array is an Array on the same frames; an Array can't drive a single number.
from splatting_blender.core import arrays as A  # noqa: E402
from splatting_blender.core.frames import sample_sharpest  # noqa: E402
from splatting_blender.nodes.frames import load_times  # noqa: E402

pick = tree.nodes["Pick Frames"]
r = engine.results(tree)
vf = r["Frame Scores"].outputs["frames"]
c0 = vf["captures"][0]
_, want = sample_sharpest(load_times(vf, c0), A.by_id(sharp)[c0["id"]], 2.0, 0.6, 31)
check(picked_info[c0["id"]].startswith(f"{len(want)} of "), f"node-built blur test = sample_sharpest ({len(want)} frames)")
sel = r["Sharp Enough"].outputs["value"]
check(sel.get("dtype") == "bool" and sel["domain"] == sharp["domain"], "Compare on Arrays gives a boolean Array on Video Frames")
check(r["Rolling Median"].outputs["value"]["domain"] == sharp["domain"], "Rolling Median keeps the domain")
ratio = tree.nodes["Blur Ratio"]
ratio.inputs["b"].default_value = 1.0
r = engine.results(tree)
check(r["Pick Frames"].state == "stale" and r["Pick Frames"].info[c0["id"]] != picked_info[c0["id"]],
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
check(states(tree)["Pick Frames"] == "baked", "back to 2 fps / 0.6: bake reused")

# Transform Frames on all captures (video frames + photos): written sizes are the predicted ones.
from splatting_blender.core.frames import transformed_size  # noqa: E402


def gn_delete_where(name: str, attr: str, data_type: str, op: str, value: float, alpha: bool = False):
    """A Geometry Nodes group that deletes the points where the named attribute (its alpha when `alpha`) compares
    `op` to `value`: vanilla nodes only."""
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    g.is_modifier = True
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
    na = g.nodes.new("GeometryNodeInputNamedAttribute")
    na.data_type = data_type
    na.inputs["Name"].default_value = attr
    cmp_n = g.nodes.new("FunctionNodeCompare")
    cmp_n.data_type, cmp_n.operation = "FLOAT", op
    if alpha:
        sep = g.nodes.new("FunctionNodeSeparateColor")
        g.links.new(na.outputs["Attribute"], sep.inputs[0])
        g.links.new(sep.outputs["Alpha"], cmp_n.inputs[0])
    else:
        g.links.new(na.outputs["Attribute"], cmp_n.inputs[0])
    cmp_n.inputs[1].default_value = value
    dg = g.nodes.new("GeometryNodeDeleteGeometry")
    g.links.new(gi.outputs[0], dg.inputs["Geometry"])
    g.links.new(cmp_n.outputs[0], dg.inputs["Selection"])
    g.links.new(dg.outputs[0], go.inputs[0])
    return g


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
# Plumbing test: plain SIFT on smaller images, no guided matching (loop detection with the vocab tree stays on).
sp["Features"].dsp_sift = False
sp["Features"].inputs["max_image_size"].default_value = 1600
sp["Features"].inputs["max_features"].default_value = 4096
sp["Match"].guided = False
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
    fa = frusta.data.attributes.get("frame") if frusta else None
    check(fa is not None and fa.domain == "FACE" and len(frusta.data.polygons) == cams["n"]
          and frusta.display_type == "WIRE", "frustums: one face per frame with a frame attribute (Spreadsheet rows)")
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
        # The same filter with vanilla Geometry Nodes through the bridge: delete where error > 1.
        gnn = tree.nodes.new("SplattingGeometryNodesNode")
        gnn.node_group = gn_delete_where("Error filter", "error", "FLOAT", "GREATER_THAN", 1.0)
        tree.links.new(tree.nodes["Mapper"].outputs["points"], gnn.inputs["points"])
        r = engine.results(tree)
        check(r[gnn.name].state == "missing", f"Geometry Nodes waits for a bake: {r[gnn.name].state} {r[gnn.name].error}")
        engine.bake(tree, gnn.name)
        runtime.run_until_idle(120)
        r = engine.results(tree)
        go_ = r[gnn.name].outputs.get("points", {})
        gz = scene3d.load_npz(go_) if go_.get("ready") else {}
        check(r[gnn.name].state == "baked" and go_.get("n") == want and "error" in gz
              and float(gz["error"].max()) <= 1.0 and "rgb" in gz,
              f"Geometry Nodes bridge keeps {go_.get('n')} (want {want}): {r[gnn.name].state} {r[gnn.name].error}")
        bpy.data.node_groups["Error filter"].nodes["Compare"].inputs[1].default_value = 2.0
        engine.touch()
        check(engine.results(tree)[gnn.name].state == "stale", "editing the Geometry Nodes group makes the bake stale")
        # Muting passes the input through (Blender's internal links), as in Blender's own trees.
        ix_m = tree.nodes.new("SplattingIndexNode")
        tree.links.new(fp.outputs["points"], ix_m.inputs["data"])
        n_on = len(A.load(engine.results(tree)[ix_m.name].outputs["index"])[0])
        fp.mute = True
        engine.touch()
        n_off = len(A.load(engine.results(tree)[ix_m.name].outputs["index"])[0])
        fp.mute = False
        engine.touch()
        check(n_on == want and n_off == len(e), f"muted Filter Points passes every point on: {n_on} → {n_off}")
        tree.nodes.remove(ix_m)
        # A node group: Group Input → Filter Points → Group Output, evaluated per group node with its inputs;
        # a baked node inside (Neighbour Distance) bakes from the group node and hashes as it would outside.
        from splatting_blender.nodes import groups as G  # noqa: E402

        grp = bpy.data.node_groups.new("Points Group", engine.TREE_IDNAME)
        grp.interface.new_socket("Points", in_out="INPUT", socket_type=fp.inputs["points"].bl_idname)
        grp.interface.new_socket("Selection", in_out="INPUT", socket_type=fp.inputs["selection"].bl_idname)
        grp.interface.new_socket("Points", in_out="OUTPUT", socket_type=fp.outputs["points"].bl_idname)
        grp.interface.new_socket("Distance", in_out="OUTPUT", socket_type="SplattingSocketArray")
        gi, go = grp.nodes.new("NodeGroupInput"), grp.nodes.new("NodeGroupOutput")
        gfp = grp.nodes.new("SplattingFilterPointsNode")
        gnd = grp.nodes.new("SplattingNeighbourDistanceNode")
        grp.links.new(gi.outputs[0], gfp.inputs["points"])
        grp.links.new(gi.outputs[1], gfp.inputs["selection"])
        grp.links.new(gfp.outputs["points"], go.inputs[0])
        grp.links.new(gfp.outputs["points"], gnd.inputs["points"])
        grp.links.new(gnd.outputs["distance"], go.inputs[1])
        gn = tree.nodes.new(engine.GROUP_IDNAME)
        gn.node_tree = grp
        G.sync_all()
        tree.links.new(tree.nodes["Mapper"].outputs["points"], gn.inputs[0])
        tree.links.new(cmp_.outputs["value"], gn.inputs[1])
        gn2 = tree.nodes.new(engine.GROUP_IDNAME)  # a second use, Selection unlinked: every point
        gn2.node_tree = grp
        G.sync_all()
        tree.links.new(tree.nodes["Mapper"].outputs["points"], gn2.inputs[0])
        r = engine.results(tree)
        g_pts, g_dist = gn.outputs[0].identifier, gn.outputs[1].identifier
        g_out, g2_out = r[gn.name].outputs.get(g_pts, {}), r[gn2.name].outputs.get(g_pts, {})
        check([s.name for s in gn.inputs] == ["Points", "Selection"] and g_out.get("n") == want
              and g_out.get("hash") == fout.get("hash") and g2_out.get("n") == len(e),
              f"group instances: {g_out.get('n')} (= Filter Points outside, same hash) and {g2_out.get('n')} points: "
              f"{r[gn.name].state} {r[gn.name].error}")
        engine.show_instance(grp.name, tree.name, (gn.name,))
        inner = engine.results(grp)
        check(inner[gfp.name].outputs["points"]["n"] == want and inner[gnd.name].state == "missing"
              and r[gn.name].state == "missing", f"inside the shown instance: {inner[gnd.name].state}, group {r[gn.name].state}")
        queued = engine.bake(tree, gn.name)
        runtime.run_until_idle(600)
        r = engine.results(tree)
        dist = r[gn.name].outputs.get(g_dist)
        check(queued == [f"{gn.name}/{gnd.name}"] and r[gn.name].state == "baked" and dist and dist.get("ready")
              and len(A.load(dist)[0]) == want, f"baking the group bakes inside it: {queued} {r[gn.name].state}")
        engine.free(grp, gnd.name)
        check(engine.results(tree)[gn.name].state == "missing", "free inside a group frees that instance's bake")
        tree.nodes.remove(gn)
        tree.nodes.remove(gn2)
        bpy.data.node_groups.remove(grp)
        # A single Boolean on the Selection applies to every point; unlinked keeps all.
        fpb = tree.nodes.new("SplattingFilterPointsNode")
        tree.links.new(tree.nodes["Mapper"].outputs["points"], fpb.inputs["points"])
        r = engine.results(tree)
        check(r[fpb.name].state == "ready" and r[fpb.name].outputs["points"].get("n") == len(e),
              f"Filter Points without a Selection keeps all: {r[fpb.name].state} {r[fpb.name].error} {r[fpb.name].info}")
        bn = tree.nodes.new("SplattingBooleanNode")
        tree.links.new(bn.outputs["value"], fpb.inputs["selection"])
        bn.value = True
        r = engine.results(tree)
        check(r[fpb.name].state == "ready" and r[fpb.name].outputs["points"].get("n") == len(e),
              f"Filter Points with Boolean True keeps all: {r[fpb.name].state} {r[fpb.name].error} {r[fpb.name].info}")
        bn.value = False
        r = engine.results(tree)
        check(r[fpb.name].state == "ready" and r[fpb.name].outputs["points"].get("n") == 0,
              f"Filter Points with Boolean False: an empty set: {r[fpb.name].state} {r[fpb.name].error} {r[fpb.name].info}")
        # Random Value with nothing linked is a field: made on the Points it reaches, directly or through Compare,
        # with the same values as the Array a Random Value linked to those Points gives.
        rv = tree.nodes.new("SplattingRandomValueNode")
        next(s for s in rv.inputs if s.identifier == "probability").default_value = 0.25
        tree.links.new(rv.outputs["value"], fpb.inputs["selection"])
        rv_a = tree.nodes.new("SplattingRandomValueNode")
        next(s for s in rv_a.inputs if s.identifier == "probability").default_value = 0.25
        tree.links.new(tree.nodes["Mapper"].outputs["points"], rv_a.inputs["points"])
        r = engine.results(tree)
        got_a = int(np.concatenate(A.load(r[rv_a.name].outputs["value"])).sum())
        n_f = r[fpb.name].outputs["points"].get("n")
        check(r[fpb.name].state == "ready" and n_f == got_a and 0.2 < n_f / len(e) < 0.3,
              f"Random Value field on Filter Points keeps {n_f} (Array version {got_a}) of {len(e)}: {r[fpb.name].error}")
        rv.data_type = "FLOAT"
        rv.float_distribution = "NORMAL"
        rv_c = tree.nodes.new("SplattingCompareNode")
        rv_c.operation = "GREATER_THAN"
        tree.links.new(rv.outputs["value"], next(s for s in rv_c.inputs if s.identifier == "a"))
        next(s for s in rv_c.inputs if s.identifier == "b").default_value = 1.0  # the default Mean
        tree.links.new(rv_c.outputs["value"], fpb.inputs["selection"])
        r = engine.results(tree)
        n_f = r[fpb.name].outputs.get("points", {}).get("n") or 0
        check(r[rv_c.name].state == "ready" and r[fpb.name].state == "ready" and 0.4 < n_f / len(e) < 0.6,
              f"normal field through Compare keeps {n_f} of {len(e)}: {r[fpb.name].state} {r[fpb.name].error}")
        rv_s = tree.nodes.new("SplattingRollingNode")
        tree.links.new(rv.outputs["value"], rv_s.inputs["array"])
        r = engine.results(tree)
        check(r[rv_s.name].state == "error" and "field" in (r[rv_s.name].error or ""),
              f"a field without data says so: {r[rv_s.name].state} {r[rv_s.name].error}")
        for nd in (rv, rv_a, rv_c, rv_s):
            tree.nodes.remove(nd)
        tree.links.new(bn.outputs["value"], fpb.inputs["selection"])
        # Empty Points flow on: Point Attributes, Index, another Filter Points and the Viewer take them.
        e_pa = tree.nodes.new("SplattingPointAttributesNode")
        e_ix = tree.nodes.new("SplattingIndexNode")
        e_fp = tree.nodes.new("SplattingFilterPointsNode")
        for nd, sid in ((e_pa, "points"), (e_ix, "data"), (e_fp, "points")):
            tree.links.new(fpb.outputs["points"], nd.inputs[sid])
        tree.links.new(bn.outputs["value"], e_fp.inputs["selection"])
        e_v = tree.nodes.new("SplattingViewerNode")
        tree.links.new(fpb.outputs["points"], e_v.inputs["data"])
        r = engine.results(tree)
        check(all(r[nd.name].state == "ready" for nd in (e_pa, e_ix)) and r[e_fp.name].state == "ready"
              and r[e_fp.name].outputs["points"].get("n") == 0,
              f"empty Points downstream: {[(nd.bl_label, r[nd.name].state, r[nd.name].error) for nd in (e_pa, e_ix, e_fp)]}")
        try:
            V.refresh(e_v)
            check(True, "viewer shows empty Points")
        except Exception as ex:  # noqa: BLE001
            check(False, f"viewer on empty Points: {ex!r}")
        for nd in (e_pa, e_ix, e_fp, e_v):
            tree.nodes.remove(nd)
        tree.nodes.remove(fpb)
        tree.nodes.remove(bn)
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
        next(s for s in paint.inputs if s.identifier == "colour").default_value = (1.0, 0.0, 0.0, 1.0)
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
              and sum(int(a.sum()) for a in seen) == int(views.sum()) and float(np.median(np.concatenate(jump))) < 0.3,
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

        # Filter Cameras: every 3rd frame of each capture from Index → Math Modulo 3 → Compare = 0 (instant mask);
        # the Viewer shows those; a bake keeps only those.
        from splatting_blender.nodes.points import add_capture_selection, add_every_nth
        scs = tree.nodes.new("SplattingSelectCamerasNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], scs.inputs["cameras"])
        tree.links.new(add_every_nth(tree, tree.nodes["Mapper"].outputs["cameras"], 3), scs.inputs["selection"])
        r = engine.results(tree)
        sc_out = r[scs.name].outputs.get("cameras", {})
        z0 = scene3d.load_npz(cams)
        want = sum(len(range(0, e - s, 3)) for _c, s, e in __import__("splatting_blender.core.sfm", fromlist=["x"]).capture_groups(z0["names"]))
        check(r[scs.name].state == "ready" and sc_out.get("n") == want and len(scene3d.load_npz(sc_out)["names"]) == want,
              f"select every 3rd: {r[scs.name].state} {r[scs.name].error} {r[scs.name].info} want {want}")
        # A Boolean on Filter Cameras' Selection keeps every frame (true) or none (false).
        scb = tree.nodes.new("SplattingSelectCamerasNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], scb.inputs["cameras"])
        bc = tree.nodes.new("SplattingBooleanNode")
        tree.links.new(bc.outputs["value"], scb.inputs["selection"])
        bc.value = True
        r = engine.results(tree)
        check(r[scb.name].state == "ready" and r[scb.name].outputs["cameras"].get("n") == len(z0["names"]),
              f"Filter Cameras with Boolean True keeps all: {r[scb.name].state} {r[scb.name].error} {r[scb.name].info}")
        bc.value = False
        r = engine.results(tree)
        check(r[scb.name].state == "ready" and r[scb.name].outputs["cameras"].get("n") == 0,
              f"Filter Cameras with Boolean False: an empty set: {r[scb.name].state} {r[scb.name].error} {r[scb.name].info}")
        rvc = tree.nodes.new("SplattingRandomValueNode")
        tree.links.new(rvc.outputs["value"], scb.inputs["selection"])
        r = engine.results(tree)
        n_c = r[scb.name].outputs.get("cameras", {}).get("n") or 0
        check(r[scb.name].state == "ready" and 0.3 < n_c / len(z0["names"]) < 0.7,
              f"Random Value field on Filter Cameras keeps {n_c} of {len(z0['names'])}: {r[scb.name].error}")
        tree.nodes.remove(rvc)
        tree.links.new(bc.outputs["value"], scb.inputs["selection"])
        # Empty Cameras flow on: Index, Capture Selection, another Filter Cameras, Join with a full set, the Viewer;
        # a baked node (Undistort) says so instead of starting a worker.
        e_ix = tree.nodes.new("SplattingIndexNode")
        e_cs = tree.nodes.new("SplattingCaptureSelectionNode")
        e_fc = tree.nodes.new("SplattingSelectCamerasNode")
        e_j = tree.nodes.new("SplattingJoinNode")
        e_j.data_type = "CAMERAS"
        for nd, sid in ((e_ix, "data"), (e_cs, "data"), (e_fc, "cameras")):
            tree.links.new(scb.outputs["cameras"], nd.inputs[sid])
        tree.links.new(e_ix.outputs["index"], e_fc.inputs["selection"])
        tree.links.new(scb.outputs["cameras"], e_j.inputs["cameras"])
        tree.links.new(scs.outputs["cameras"], e_j.inputs["cameras"])
        e_ud = tree.nodes.new("SplattingUndistortNode")
        tree.links.new(scb.outputs["cameras"], e_ud.inputs["cameras"])
        tree.links.new(tree.nodes["Features"].inputs["frames"].links[0].from_socket, e_ud.inputs["frames"])
        e_v = tree.nodes.new("SplattingViewerNode")
        tree.links.new(scb.outputs["cameras"], e_v.inputs["data"])
        r = engine.results(tree)
        check(all(r[nd.name].state == "ready" for nd in (e_ix, e_cs)) and r[e_fc.name].state in ("ready", "error"),
              f"empty Cameras downstream: {[(nd.bl_label, r[nd.name].state, r[nd.name].error) for nd in (e_ix, e_cs, e_fc)]}")
        check(r[e_ud.name].state == "error" and "no frames" in (r[e_ud.name].error or ""),
              f"Undistort refuses empty Cameras: {r[e_ud.name].state} {r[e_ud.name].error}")
        check(r[e_j.name].state == "ready" and r[e_j.name].outputs["cameras"].get("n") == want,
              f"Join of empty + every 3rd keeps {want}: {r[e_j.name].state} {r[e_j.name].error} {r[e_j.name].info}")
        try:
            V.refresh(e_v)
            check(True, "viewer shows empty Cameras")
        except Exception as ex:  # noqa: BLE001
            check(False, f"viewer on empty Cameras: {ex!r}")
        # A Viewer looking through a camera, with points: when both filters turn empty, the cloud empties and the
        # look-through camera goes (nothing to look through).
        lp = tree.nodes.new("SplattingFilterPointsNode")
        tree.links.new(tree.nodes["Mapper"].outputs["points"], lp.inputs["points"])
        tree.links.new(bc.outputs["value"], lp.inputs["selection"])
        lv = tree.nodes.new("SplattingViewerNode")
        tree.links.new(scb.outputs["cameras"], lv.inputs["data"])
        tree.links.new(lp.outputs["points"], lv.inputs["data"])
        lv.look_through = True
        bc.value = True
        engine.results(tree)
        V.refresh(lv)
        cloud = lambda: next((o for o in bpy.data.objects if o.name.startswith(f"{lv.name}: ") and o.type == "POINTCLOUD"), None)  # noqa: E731
        n_full = len(cloud().data.points) if cloud() else -1
        bc.value = False
        engine.results(tree)
        try:
            V.refresh(lv)
            ok = True
        except Exception as ex:  # noqa: BLE001
            ok = repr(ex)
        cam_left = any(o.name == f"{lv.name}: camera" for o in bpy.data.objects)
        check(ok is True and n_full > 0 and cloud() is not None and len(cloud().data.points) == 0 and not cam_left,
              f"viewer empties its cloud ({n_full} → {len(cloud().data.points) if cloud() else None}) and drops the "
              f"look-through camera ({cam_left}): {ok}")
        lv.look_through = False
        for nd in (lp, lv):
            tree.nodes.remove(nd)
        for nd in (e_ix, e_cs, e_fc, e_j, e_ud, e_v):
            tree.nodes.remove(nd)
        tree.nodes.remove(scb)
        tree.nodes.remove(bc)
        # A tree saved with Filter Cameras' own Every N-th socket migrates to the same nodes, value kept.
        old = tree.nodes.new("SplattingSelectCamerasNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], old.inputs["cameras"])
        s_every = old.inputs.new("SplattingSocketInt_select_cameras_every", "Every N-th", identifier="every")
        s_every.default_value = 3
        old.sync_sockets()
        r = engine.results(tree)
        check(not any(s.identifier == "every" for s in old.inputs) and r[old.name].outputs.get("cameras", {}).get("n") == want,
              f"old Every N-th = 3 migrates to Index → Modulo → Compare: {r[old.name].info}")
        tree.nodes.remove(old)
        # Capture Selection: the dropdown lists the captures; ticking one keeps only its frames.
        groups = __import__("splatting_blender.core.sfm", fromlist=["x"]).capture_groups(z0["names"])
        cap0, n0 = groups[0][0], groups[0][2] - groups[0][1]
        csn = tree.nodes.new("SplattingCaptureSelectionNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], csn.inputs["data"])
        sc2 = tree.nodes.new("SplattingSelectCamerasNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], sc2.inputs["cameras"])
        tree.links.new(csn.outputs["selection"], sc2.inputs["selection"])
        engine.results(tree)
        items = csn.choice_items("captures")
        check([v for v, _l in items] == [c for c, _s, _e in groups], f"capture dropdown lists {items}")
        bpy.ops.splatting.toggle_choice(tree=tree.name, node=csn.name, prop="captures", value=cap0)
        r = engine.results(tree)
        check(csn.captures == cap0 and r[sc2.name].outputs.get("cameras", {}).get("n") == n0,
              f"capture selection keeps {cap0}: {r[csn.name].info} {r[sc2.name].info} want {n0}")
        bpy.ops.splatting.toggle_choice(tree=tree.name, node=csn.name, prop="captures", value="")
        check(csn.captures == "", "dropdown All clears the picks")
        for nd in (csn, sc2):
            tree.nodes.remove(nd)
        # A Filter Cameras saved with a Captures text migrates to a Capture Selection node.
        old = tree.nodes.new("SplattingSelectCamerasNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], old.inputs["cameras"])
        old["captures"] = cap0
        old.sync_sockets()
        r = engine.results(tree)
        check("captures" not in old.keys() and r[old.name].outputs.get("cameras", {}).get("n") == n0,
              f"old Captures text migrates: {r[old.name].info}")
        tree.nodes.remove(old)
        # Join Cameras: every 3rd frame (scs) + all frames of the last capture → the union, one model.
        cap_l, (sl, el) = groups[-1][0], groups[-1][1:]
        scl = tree.nodes.new("SplattingSelectCamerasNode")
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], scl.inputs["cameras"])
        tree.links.new(add_capture_selection(tree, tree.nodes["Mapper"].outputs["cameras"], cap_l), scl.inputs["selection"])
        jc = tree.nodes.new("SplattingJoinNode")
        jc.data_type = "CAMERAS"
        tree.links.new(scs.outputs["cameras"], jc.inputs["cameras"])
        tree.links.new(scl.outputs["cameras"], jc.inputs["cameras"])
        union = want - len(range(0, el - sl, 3)) + (el - sl)
        r = engine.results(tree)
        check(r[jc.name].state == "ready" and r[jc.name].outputs.get("cameras", {}).get("n") == union,
              f"join cameras (every 3rd + {cap_l}): {r[jc.name].state} {r[jc.name].error} {r[jc.name].info} want {union}")
        for nd in (jc, scl):
            tree.nodes.remove(nd)
        # Join Points (baked): the same points twice, Source 0 then 1; a saved Merge Points becomes a Join.
        import numpy as np
        mp = tree.nodes.new("SplattingMergePointsNode")
        mp.name = "Old Merge"
        rr = tree.nodes.new("NodeReroute")  # one pair of sockets holds one link: the second copy via a reroute
        tree.links.new(tree.nodes["Mapper"].outputs["points"], rr.inputs[0])
        tree.links.new(tree.nodes["Mapper"].outputs["points"], mp.inputs["points"])
        tree.links.new(rr.outputs[0], mp.inputs["points"])
        mp.sync_sockets()
        jp = tree.nodes.get("Old Merge")
        check(jp is not None and jp.bl_idname == "SplattingJoinNode" and jp.data_type == "POINTS"
              and len(jp.inputs["points"].links) == 2 and jp.kind == "BAKED", f"Merge Points migrates to Join: {jp and jp.bl_idname}")
        if jp is not None:
            engine.bake(tree, jp.name)
            runtime.run_until_idle(timeout=300)
            r = engine.results(tree)
            pj = r[jp.name].outputs.get("points", {})
            mh = r["Mapper"].outputs["points"]
            with np.load(Path(mh["bake_dir"]) / mh["file"]) as z:
                n_mapper = len(z["xyz"])
            src = np.concatenate(A.load(r[jp.name].outputs["source"])) if r[jp.name].state == "baked" else np.zeros(0)
            check(pj.get("n") == 2 * n_mapper and list(np.bincount(src)) == [n_mapper, n_mapper],
                  f"join points: {r[jp.name].state} {r[jp.name].error} {r[jp.name].info}")
            tree.nodes.remove(jp)
        tree.nodes.remove(rr)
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

        # Undistort (Features' frames + the mapper's Cameras) → Views → Resize Frames (half) → Train Splats → Viewer.
        fsrc = tree.nodes["Features"].inputs["frames"].links[0].from_socket
        ud = tree.nodes.new("SplattingUndistortNode")
        tree.links.new(fsrc, ud.inputs["frames"])
        tree.links.new(tree.nodes["Mapper"].outputs["cameras"], ud.inputs["cameras"])
        rv = tree.nodes.new("SplattingResizeFramesNode")
        tree.links.new(ud.outputs["views"], rv.inputs["views"])
        ts = tree.nodes.new("SplattingTrainSplatsNode")
        tree.links.new(rv.outputs["views"], ts.inputs["views"])
        tree.links.new(tree.nodes["Mapper"].outputs["points"], ts.inputs["points"])
        engine.bake(tree, ud.name)
        runtime.run_until_idle(timeout=1800)
        r = engine.results(tree)
        uv = r[ud.name].outputs.get("views", {})
        nf = sum(len(c["names"]) for c in uv.get("captures", []))
        check(r[ud.name].state == "baked" and nf == uv.get("n") == cams["n"]
              and all((Path(uv["bake_dir"]) / c["dir"] / c["names"][0]).is_file() for c in uv["captures"]),
              f"undistort: {r[ud.name].state} {r[ud.name].error} {r[ud.name].info}")
        if r[ud.name].state == "baked":
            long0 = max(uv["captures"][0]["width"], uv["captures"][0]["height"])
            sk(rv, "long_side").default_value = long0 // 2
            sk(ts, "steps").default_value = 300
            tree.links.new(add_every_nth(tree, rv.outputs["views"], 4, per_capture=False), ts.inputs["held_out"])
            engine.bake(tree, ts.name)
            runtime.run_until_idle(timeout=1800)
            r = engine.results(tree)
            vv = r[rv.name].outputs.get("views", {})
            ok = r[rv.name].state == "baked" and vv.get("n") == uv["n"]
            if ok:
                k0, k1 = scene3d.load_npz(uv)["K"], scene3d.load_npz(vv)["K"]
                c1 = vv["captures"][0]
                img = bpy.data.images.load(str(Path(vv["bake_dir"]) / c1["dir"] / c1["names"][0]))
                ok = (max(k1[0, 4:6]) == long0 // 2 and tuple(img.size) == tuple(int(v) for v in k1[0, 4:6])
                      and abs(k1[0, 0] / k0[0, 0] - k1[0, 4] / k0[0, 4]) < 0.01)
                bpy.data.images.remove(img)
            check(ok, f"resize views: {r[rv.name].state} {r[rv.name].error} {r[rv.name].info}")
            sp = r[ts.name].outputs.get("splats", {})
            check(r[ts.name].state == "baked" and sp.get("n", 0) > 0 and (Path(sp["bake_dir"]) / sp["file"]).is_file(),
                  f"train splats: {r[ts.name].state} {r[ts.name].error} {r[ts.name].info}")
            held = str((r[ts.name].info or {}).get("frames", ""))
            check(f"{(uv['n'] + 3) // 4:,} held out" in held, f"held out every 4th by Index → Modulo → Compare: {held}")
            if sp.get("n"):
                vs = tree.nodes.new("SplattingViewerNode")
                tree.links.new(ts.outputs["splats"], vs.inputs["data"])
                tree.links.new(rv.outputs["views"], vs.inputs["data"])
                vs.look_through = True
                V.refresh(vs)
                objs = [o for o in bpy.data.objects if o.name.startswith(f"{vs.name}: ")]
                check(any(o.type == "POINTCLOUD" and o.data.type == "GAUSSIAN_SPLAT" and len(o.data.points) == sp["n"]
                          and "radiance:sh_14" in o.data.attributes for o in objs)
                      and any(o.type == "CAMERA" for o in objs),
                      f"viewer shows the splats and looks through the views: {[o.name for o in objs]}")
                vs.look_through = False
                vs.splats_as_dots = True
                V.refresh(vs)
                objs = [o for o in bpy.data.objects if o.name.startswith(f"{vs.name}: ") and o.type == "POINTCLOUD"]
                check(len(objs) == 1 and objs[0].data.type != "GAUSSIAN_SPLAT" and 0 < len(objs[0].data.points) <= sp["n"]
                      and "Col" in objs[0].data.attributes, f"viewer shows the splats as dots: {[o.name for o in objs]}")
                vs.splats_as_dots = False
                # Splat cleanup: Splat Attributes → Compare → Filter Splats (instant); Neighbour Distance (baked) on
                # the filtered splats; a Random Value field on Filter Splats; the Viewer draws only the kept ones.
                sa = tree.nodes.new("SplattingSplatAttributesNode")
                tree.links.new(ts.outputs["splats"], sa.inputs["splats"])
                sc = tree.nodes.new("SplattingCompareNode")
                sc.operation = "GREATER_EQUAL"
                tree.links.new(sa.outputs["opacity"], next(s for s in sc.inputs if s.identifier == "a"))
                next(s for s in sc.inputs if s.identifier == "b").default_value = 0.05
                fs = tree.nodes.new("SplattingFilterSplatsNode")
                tree.links.new(ts.outputs["splats"], fs.inputs["splats"])
                tree.links.new(sc.outputs["value"], fs.inputs["selection"])
                r = engine.results(tree)
                op = A.load(r[sa.name].outputs["opacity"])[0] if r[sa.name].state == "ready" else np.zeros(0)
                want_s = int((op >= 0.05).sum())
                fso = r[fs.name].outputs.get("splats", {})
                check(r[sa.name].state == "ready" and len(op) == sp["n"] and r[fs.name].state == "ready"
                      and fso.get("n") == want_s and 0 < want_s <= sp["n"],
                      f"Filter Splats by opacity keeps {fso.get('n')} of {sp['n']} (want {want_s}): {r[fs.name].error} {r[sa.name].info}")
                # The same with vanilla Geometry Nodes: delete where radiance:base's alpha (opacity) < 0.05.
                gns = tree.nodes.new("SplattingGeometryNodesNode")
                gns.data_type = "SPLATS"
                gns.node_group = gn_delete_where("Opacity filter", "radiance:base", "FLOAT_COLOR", "LESS_THAN", 0.05,
                                                 alpha=True)
                tree.links.new(ts.outputs["splats"], gns.inputs["splats"])
                engine.bake(tree, gns.name)
                runtime.run_until_idle(120)
                r = engine.results(tree)
                gso = r[gns.name].outputs.get("splats", {})
                check(r[gns.name].state == "baked" and gso.get("n") == want_s,
                      f"Geometry Nodes bridge on splats keeps {gso.get('n')} (want {want_s}): {r[gns.name].error}")
                # Train → Filter Splats → Train: the second run continues from the kept Gaussians.
                ts2 = tree.nodes.new("SplattingTrainSplatsNode")
                tree.links.new(rv.outputs["views"], ts2.inputs["views"])
                check(engine.results(tree)[ts2.name].state == "error", "Train Splats needs Points or Splats")
                tree.links.new(fs.outputs["splats"], ts2.inputs["splats"])
                next(s for s in ts2.inputs if s.identifier == "steps").default_value = 300
                engine.bake(tree, ts2.name)
                runtime.run_until_idle(timeout=600)
                r = engine.results(tree)
                check(r[ts2.name].state == "baked" and f"from {want_s:,} Gaussians" in r[ts2.name].info.get("Gaussians", ""),
                      f"Train Splats continues from Filter Splats: {r[ts2.name].state} {r[ts2.name].error} {r[ts2.name].info}")
                nd_ = tree.nodes.new("SplattingNeighbourDistanceNode")
                tree.links.new(fs.outputs["splats"], nd_.inputs["splats"])
                engine.bake(tree, nd_.name)
                runtime.run_until_idle(timeout=600)
                r = engine.results(tree)
                dist = r[nd_.name].outputs.get("distance", {})
                dv = A.load(dist)[0] if r[nd_.name].state == "baked" else np.zeros(0)
                check(r[nd_.name].state == "baked" and len(dv) == want_s and (dv > 0).mean() > 0.9,
                      f"neighbour distance on the filtered splats: {r[nd_.name].state} {r[nd_.name].error} {r[nd_.name].info}")
                fs2 = tree.nodes.new("SplattingFilterSplatsNode")
                tree.links.new(fs.outputs["splats"], fs2.inputs["splats"])
                c2 = tree.nodes.new("SplattingCompareNode")
                c2.operation = "LESS_EQUAL"
                tree.links.new(nd_.outputs["distance"], next(s for s in c2.inputs if s.identifier == "a"))
                next(s for s in c2.inputs if s.identifier == "b").default_value = float(np.median(dv)) if len(dv) else 0.0
                tree.links.new(c2.outputs["value"], fs2.inputs["selection"])
                r = engine.results(tree)
                n2 = r[fs2.name].outputs.get("splats", {}).get("n")
                check(r[fs2.name].state == "ready" and n2 == int((dv <= np.median(dv)).sum()),
                      f"Filter Splats by neighbour distance keeps {n2} of {want_s}: {r[fs2.name].error}")
                vs2 = tree.nodes.new("SplattingViewerNode")
                tree.links.new(fs2.outputs["splats"], vs2.inputs["data"])
                V.refresh(vs2)
                objs = [o for o in bpy.data.objects if o.name.startswith(f"{vs2.name}: ") and o.type == "POINTCLOUD"]
                check(len(objs) == 1 and len(objs[0].data.points) == n2,
                      f"viewer draws only the kept splats: {[(o.name, len(o.data.points)) for o in objs]} want {n2}")
                rvs = tree.nodes.new("SplattingRandomValueNode")
                tree.links.new(rvs.outputs["value"], fs2.inputs["selection"])
                r = engine.results(tree)
                n3 = r[fs2.name].outputs.get("splats", {}).get("n") or 0
                check(r[fs2.name].state == "ready" and 0.35 < n3 / max(want_s, 1) < 0.65,
                      f"Random Value field on Filter Splats keeps {n3} of {want_s}: {r[fs2.name].error}")
                for x in (sa, sc, fs, nd_, fs2, c2, vs2, rvs):
                    tree.nodes.remove(x)

        # Depth: Monocular Depth + Render Points → Fill Depth → Prompt Depth → Fuse Depth (Small models), Viewer.
        if r[ud.name].state == "baked":
            mono = tree.nodes.new("SplattingMonocularDepthNode")
            mono.model = "SMALL"
            rp = tree.nodes.new("SplattingRenderPointsNode")
            fill = tree.nodes.new("SplattingFillDepthNode")
            pd = tree.nodes.new("SplattingPromptDepthNode")
            pd.model = "SMALL"
            fuse = tree.nodes.new("SplattingFuseDepthNode")
            tree.links.new(ud.outputs["views"], mono.inputs["views"])
            tree.links.new(tree.nodes["Mapper"].outputs["points"], rp.inputs["points"])
            tree.links.new(ud.outputs["views"], rp.inputs["views"])
            tree.links.new(rp.outputs["depth"], fill.inputs["measured"])
            tree.links.new(mono.outputs["depth"], fill.inputs["relative"])
            tree.links.new(ud.outputs["views"], pd.inputs["views"])
            tree.links.new(fill.outputs["depth"], pd.inputs["prompt"])
            tree.links.new(pd.outputs["depth"], fuse.inputs["depth"])
            tree.links.new(ud.outputs["views"], fuse.inputs["views"])
            engine.bake(tree, fuse.name)
            runtime.run_until_idle(timeout=1800)
            r = engine.results(tree)
            for nd in (mono, rp, fill, pd, fuse):
                check(r[nd.name].state == "baked", f"{nd.bl_label}: {r[nd.name].state} {r[nd.name].error} {r[nd.name].info}")
            dm_, dr_ = r[mono.name].outputs.get("depth", {}), r[rp.name].outputs.get("depth", {})
            check(dm_.get("kind") == "relative" and dr_.get("kind") == "metric" and dm_.get("n") == dr_.get("n") == uv["n"],
                  f"depth maps: monocular {dm_.get('kind')} {dm_.get('n')}, rendered {dr_.get('kind')} {dr_.get('n')} of {uv['n']}")
            pdo = r[pd.name].outputs.get("depth", {})
            if pdo.get("keys"):
                import numpy as np
                k0 = pdo["keys"][0]
                d = np.load(Path(pdo["bake_dir"]) / pdo["dir"] / f"{k0}.npy").astype(np.float32)
                m = np.load(Path(dr_["bake_dir"]) / dr_["dir"] / f"{k0}.npy").astype(np.float32)
                ratio = float(np.median(d[d > 0]) / np.median(m[m > 0])) if (m > 0).any() and (d > 0).any() else 0.0
                check(0.8 < ratio < 1.25, f"prompted depth at the points' scale: median ratio {ratio:.3f}")
            # Fuse Depth outputs a Volume; Volume to Points makes the fused Points of it.
            vh = r[fuse.name].outputs.get("volume", {})
            v2p = tree.nodes.new("SplattingVolumeToPointsNode")
            tree.links.new(fuse.outputs["volume"], v2p.inputs["volume"])
            r = engine.results(tree)
            fp = r[v2p.name].outputs.get("points", {})
            vsz = r[v2p.name].outputs.get("voxel_size", {}).get("value")
            check(vsz is not None and abs(vsz - sk(fuse, "voxel").default_value) < 1e-6,
                  f"Volume to Points' Voxel Size {vsz} = Fuse Depth's {sk(fuse, 'voxel').default_value}")
            check([s.identifier for s in fuse.outputs] == ["volume"] and fp.get("n", 0) > 500
                  and fp.get("n") == vh.get("n") and fp.get("coords", {}).get("root") == uv.get("coords", {}).get("root"),
                  f"fuse depth: {vh.get('n')} voxels → Volume to Points {fp.get('n')} points")
            # Multi-view Votes on the fused Volume (the maps it was fused from): Empty Share ≤ 0.3 → Filter Volume.
            import numpy as np
            from splatting_blender.core import arrays as A

            mv = tree.nodes.new("SplattingMultiviewVotesNode")
            tree.links.new(fuse.outputs["volume"], mv.inputs["volume"])
            tree.links.new(pd.outputs["depth"], mv.inputs["depth"])
            tree.links.new(ud.outputs["views"], mv.inputs["views"])
            engine.bake(tree, mv.name)
            runtime.run_until_idle(timeout=900)
            r = engine.results(tree)
            check(r[mv.name].state == "baked", f"Multi-view Votes: {r[mv.name].state} {r[mv.name].error}")
            if r[mv.name].state == "baked":
                full_ = A.load(r[mv.name].outputs["full"])[0]
                share_ = A.load(r[mv.name].outputs["share"])[0]
                check(len(share_) == vh.get("n") and np.median(full_) >= sk(fuse, "min_views").default_value * 0.5
                      and float(np.median(share_)) < 0.3,
                      f"votes on {len(share_)} of {vh.get('n')} voxels: median full {np.median(full_)}, "
                      f"median empty share {np.median(share_):.2f} ({r[mv.name].info})")
                mvc = tree.nodes.new("SplattingCompareNode")
                mvc.operation = "LESS_EQUAL"
                tree.links.new(mv.outputs["share"], sk(mvc, "a"))
                sk(mvc, "b").default_value = 0.3
                mvf = tree.nodes.new("SplattingFilterVolumeNode")
                tree.links.new(fuse.outputs["volume"], mvf.inputs["volume"])
                tree.links.new(mvc.outputs["value"], mvf.inputs["selection"])
                r = engine.results(tree)
                nk = r[mvf.name].outputs.get("volume", {}).get("n") or 0
                check(r[mvf.name].state == "ready" and nk == int((share_ <= 0.3).sum()),
                      f"Empty Share ≤ 0.3 keeps {nk} of {len(share_)} voxels: {r[mvf.name].error}")
                for x in (mvc, mvf):
                    tree.nodes.remove(x)
            tree.nodes.remove(mv)
            # A saved Fuse Depth with a Points output: its links come from a new Volume to Points instead.
            old = tree.nodes.new("SplattingFuseDepthNode")
            ps = old.outputs.new(old.output_idname("points", []), "Points", identifier="points")
            vold = tree.nodes.new("SplattingViewerNode")
            tree.links.new(ps, vold.inputs["data"])
            old.sync_sockets()
            src = vold.inputs["data"].links[0].from_node if vold.inputs["data"].links else None
            check([s.identifier for s in old.outputs] == ["volume"] and src is not None
                  and src.bl_idname == "SplattingVolumeToPointsNode" and src.inputs[0].links[0].from_node == old,
                  f"saved Fuse Depth Points output → Volume to Points ({src.bl_idname if src else None})")
            for nd in (src, vold, old):
                if nd is not None:
                    tree.nodes.remove(nd)
            # PatchMatch (COLMAP binary) on every 4th frame (Filter Cameras → Undistort: its own, smaller Views)
            # → Fill Depth's Measured (a subset of the relative maps' frames) and straight into Fuse Depth.
            sc4 = tree.nodes.new("SplattingSelectCamerasNode")
            tree.links.new(tree.nodes["Mapper"].outputs["cameras"], sc4.inputs["cameras"])
            tree.links.new(add_every_nth(tree, tree.nodes["Mapper"].outputs["cameras"], 4), sc4.inputs["selection"])
            ud4 = tree.nodes.new("SplattingUndistortNode")
            tree.links.new(fsrc, ud4.inputs["frames"])
            tree.links.new(sc4.outputs["cameras"], ud4.inputs["cameras"])
            pmn = tree.nodes.new("SplattingPatchMatchNode")
            sk(pmn, "max_image_size").default_value = 400
            sk(pmn, "sources").default_value = 5
            tree.links.new(ud4.outputs["views"], pmn.inputs["views"])
            fill2 = tree.nodes.new("SplattingFillDepthNode")
            tree.links.new(pmn.outputs["depth"], fill2.inputs["measured"])
            tree.links.new(mono.outputs["depth"], fill2.inputs["relative"])
            fuse2 = tree.nodes.new("SplattingFuseDepthNode")
            sk(fuse2, "voxel").default_value = 0.05  # unscaled model, 16 frames: coarser voxels, 2 views
            sk(fuse2, "min_views").default_value = 2
            tree.links.new(pmn.outputs["depth"], fuse2.inputs["depth"])
            tree.links.new(ud4.outputs["views"], fuse2.inputs["views"])
            for nd in (fill2, fuse2):
                engine.bake(tree, nd.name)
            runtime.run_until_idle(timeout=1800)
            r = engine.results(tree)
            for nd in (pmn, fill2, fuse2):
                check(r[nd.name].state == "baked", f"{nd.bl_label}: {r[nd.name].state} {r[nd.name].error} {r[nd.name].info}")
            pmo = r[pmn.name].outputs.get("depth", {})
            common = sorted(set(pmo.get("keys", [])) & set(dr_.get("keys", [])))
            if common:
                import numpy as np
                ratios = []
                for k0 in common[:: max(1, len(common) // 10)]:
                    d = np.load(Path(pmo["bake_dir"]) / pmo["dir"] / f"{k0}.npy").astype(np.float32)
                    m = np.load(Path(dr_["bake_dir"]) / dr_["dir"] / f"{k0}.npy").astype(np.float32)
                    if (d > 0).any() and (m > 0).any():
                        ratios.append(np.median(d[d > 0]) / np.median(m[m > 0]))
                med = float(np.median(ratios)) if ratios else 0.0
                n4 = r[ud4.name].outputs.get("views", {}).get("n", 0)
                check(0.8 < med < 1.25 and max(len(pmo["keys"]), 1) >= 0.5 * n4,
                      f"patchmatch: {len(pmo['keys'])} of {n4} maps, depth / points median ratio {med:.3f}")
            check(r[fill2.name].outputs.get("depth", {}).get("n", 0) > 0
                  and r[fuse2.name].outputs.get("volume", {}).get("n", 0) > 50,
                  f"patchmatch → fill {r[fill2.name].outputs.get('depth', {}).get('n')} maps, "
                  f"→ fuse {r[fuse2.name].outputs.get('volume', {}).get('n')} voxels")

            vdp = tree.nodes.new("SplattingViewerNode")
            tree.links.new(pd.outputs["depth"], vdp.inputs["data"])
            tree.links.new(v2p.outputs["points"], vdp.inputs["data"])
            label = V.refresh(vdp)
            img = bpy.data.images.get("Splatting Viewer")
            objs = [o for o in bpy.data.objects if o.name.startswith(f"{vdp.name}: ") and o.type == "POINTCLOUD"]
            check(img is not None and img.filepath.endswith(".png") and "depth_" in img.filepath
                  and len(objs) == 1 and len(objs[0].data.points) == fp.get("n"),
                  f"viewer shows a depth map ({label}) and the fused points")
            # Volume: the same voxels as a Volume object (volume.vdb written by Blender's openvdb), back to Points,
            # and sampled at points (a fused point lies in its own voxel; its view count comes back).
            import numpy as np
            from splatting_blender.core import arrays as A
            tree.links.new(fuse.outputs["volume"], vdp.inputs["data"])
            V.refresh(vdp)
            vobj = [o for o in bpy.data.objects if o.name.startswith(f"{vdp.name}: ") and o.type == "VOLUME"]
            grids = []
            if vobj:
                vobj[0].data.grids.load()
                grids = sorted(g.name for g in vobj[0].data.grids)
            check(vh.get("n") == fp.get("n") and grids == ["color", "density", "views"],
                  f"viewer shows the Volume: {vh.get('n')} voxels, grids {grids}")
            smp = tree.nodes.new("SplattingSampleVolumeNode")
            smp_sparse = tree.nodes.new("SplattingSampleVolumeNode")
            tree.links.new(v2p.outputs["points"], smp.inputs["points"])
            tree.links.new(fuse.outputs["volume"], smp.inputs["volume"])
            tree.links.new(tree.nodes["Mapper"].outputs["points"], smp_sparse.inputs["points"])
            tree.links.new(fuse.outputs["volume"], smp_sparse.inputs["volume"])
            r = engine.results(tree)
            vp = r[v2p.name].outputs.get("points", {})
            ins = r[smp.name].outputs.get("inside", {})
            vw = r[smp.name].outputs.get("views", {})
            ok = vp.get("n") == vh.get("n") and ins.get("ready") and vw.get("ready")
            if ok:
                with np.load(Path(fp["bake_dir"]) / fp["file"]) as z:
                    stored = z["views"]
                ok = bool(A.load(ins)[0].all()) and (A.load(vw)[0] == stored).all()
            check(ok, f"Volume to Points {vp.get('n')} points; Sample Volume at the fused points: "
                      f"{r[smp.name].state} {r[smp.name].error} {r[smp.name].info}")
            check(r[smp_sparse.name].state == "ready" and r[smp_sparse.name].outputs["inside"].get("domain")
                  == r[tree.nodes["Mapper"].name].outputs["points"].get("hash"),
                  f"Sample Volume at the mapper's points: {r[smp_sparse.name].state} {r[smp_sparse.name].error} "
                  f"{r[smp_sparse.name].info}")
            tree.links.remove(next(lk for lk in tree.links if lk.from_socket == fuse.outputs["volume"] and lk.to_node == vdp))
            # Volume Attributes → Compare → Filter Volume (a kept-voxel mask) → Volume to Points, Sample Volume and the
            # Viewer follow it; Volume Boolean: Difference + Intersect = Volume 1, Union with itself = itself.
            va = tree.nodes.new("SplattingVolumeAttributesNode")
            tree.links.new(fuse.outputs["volume"], va.inputs["volume"])
            vcmp = tree.nodes.new("SplattingCompareNode")
            vcmp.operation = "GREATER_THAN"
            tree.links.new(va.outputs["views"], next(s for s in vcmp.inputs if s.identifier == "a"))
            r = engine.results(tree)
            vviews = A.load(r[va.name].outputs["views"])[0]
            thr = float(np.median(vviews))
            next(s for s in vcmp.inputs if s.identifier == "b").default_value = thr
            fv = tree.nodes.new("SplattingFilterVolumeNode")
            tree.links.new(fuse.outputs["volume"], fv.inputs["volume"])
            tree.links.new(vcmp.outputs["value"], fv.inputs["selection"])
            fv2p = tree.nodes.new("SplattingVolumeToPointsNode")
            tree.links.new(fv.outputs["volume"], fv2p.inputs["volume"])
            fsmp = tree.nodes.new("SplattingSampleVolumeNode")
            tree.links.new(v2p.outputs["points"], fsmp.inputs["points"])
            tree.links.new(fv.outputs["volume"], fsmp.inputs["volume"])
            r = engine.results(tree)
            want = int((vviews > thr).sum())
            fvn = r[fv.name].outputs.get("volume", {}).get("n")
            fpn = r[fv2p.name].outputs.get("points", {}).get("n")
            fins = A.load(r[fsmp.name].outputs["inside"])[0] if r[fsmp.name].state == "ready" else None
            check(0 < want < len(vviews) and fvn == fpn == want and fins is not None
                  and (fins == (vviews > thr)).all(),
                  f"Filter Volume View Count > {thr:g}: {fvn} of {len(vviews)} voxels (want {want}); "
                  f"Volume to Points {fpn}; Sample Volume inside {None if fins is None else int(fins.sum())}")
            tree.links.new(fv.outputs["volume"], vdp.inputs["data"])
            V.refresh(vdp)
            fobj = [o for o in bpy.data.objects if o.name.startswith(f"{vdp.name}: ") and o.type == "VOLUME"]
            check(bool(fobj) and "volume_keep_" in fobj[0].data.filepath,
                  f"viewer shows the filtered Volume ({fobj[0].data.filepath if fobj else None})")
            tree.links.remove(next(lk for lk in tree.links if lk.from_socket == fv.outputs["volume"] and lk.to_node == vdp))
            bools = {}
            for op in ("DIFFERENCE", "INTERSECT", "UNION"):
                vb = tree.nodes.new("SplattingVolumeBooleanNode")
                vb.operation = op
                tree.links.new(fuse.outputs["volume"], vb.inputs["volume_1"])
                tree.links.new((fv if op != "UNION" else fuse).outputs["volume"], vb.inputs["volume_2"])
                engine.bake(tree, vb.name)
                bools[op] = vb
            runtime.run_until_idle(timeout=600)
            r = engine.results(tree)
            bn = {op: r[vb.name].outputs.get("volume", {}).get("n") for op, vb in bools.items()}
            check(all(r[vb.name].state == "baked" for vb in bools.values())
                  and bn["INTERSECT"] == want and bn["DIFFERENCE"] == len(vviews) - want and bn["UNION"] == len(vviews),
                  f"Volume Boolean {bn} of {len(vviews)} voxels, {want} filtered: "
                  + "; ".join(f"{op} {r[vb.name].state} {r[vb.name].error}" for op, vb in bools.items()))
            # Several image inputs: the same frame of each side by side, captioned.
            vsb = tree.nodes.new("SplattingViewerNode")
            tree.links.new(ud.outputs["views"], vsb.inputs["data"])
            tree.links.new(rp.outputs["depth"], vsb.inputs["data"])
            tree.links.new(pd.outputs["depth"], vsb.inputs["data"])
            label = V.refresh(vsb)
            img = bpy.data.images.get("Splatting Viewer")
            its = V.all_items(V.sources(vsb))
            check(img is not None and "side_" in img.filepath and img.size[0] > 1.2 * img.size[1]
                  and its and its[0][1] == "side" and len(its[0][2]) == 3
                  and all(k is not None for _c, k, _p in its[0][2]),
                  f"viewer: frame + 2 depth maps side by side ({label}, {tuple(img.size) if img else None})")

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
            mitems = al.choice_items("marker_ids")
            check([v for v, _l in mitems] == [str(int(i)) for i in mz["ids"]], f"marker dropdown lists {mitems}")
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

# Parameters are Blender's own value sockets: a percentage slider, its value range checked when the node runs, and
# a tree saved with the add-on's own per-parameter socket migrates with its value and links.
st = tree.nodes.new("SplattingArrayStatisticNode")
pct = st.inputs["Percentile"]
check(pct.bl_idname == "NodeSocketFloatPercentage" and abs(pct.default_value - 99.0) < 1e-6,
      f"Percentile is {pct.bl_idname} = {pct.default_value}")
pct.default_value = 150.0
r = engine.results(tree)
check("at most 100" in (r[st.name].error or ""), f"out-of-range Percentile: {r[st.name].error}")
st.inputs.remove(pct)
legacy = st.inputs.new("SplattingSocketFloat_array_statistic_percentile", "Percentile", identifier="percentile")
legacy.default_value = 42.0
st.sync_sockets()
pct = st.inputs["Percentile"]
check(pct.bl_idname == "NodeSocketFloatPercentage" and abs(pct.default_value - 42.0) < 1e-6,
      f"legacy Percentile socket migrates: {pct.bl_idname} = {pct.default_value}")
# A legacy socket that was never edited reads the parameter's default (Blender stores only changed values), and
# a hidden one (Math's unused C) stays hidden, so neither changes the node's hash.
st.inputs.remove(pct)
st.inputs.new("SplattingSocketFloat_array_statistic_percentile", "Percentile", identifier="percentile")
st.sync_sockets()
pct = st.inputs["Percentile"]
check(abs(pct.default_value - 99.0) < 1e-6, f"unedited legacy Percentile migrates as the default: {pct.default_value}")
mth = tree.nodes.new("SplattingMathNode")
c_old = next(s for s in mth.inputs if s.identifier == "c")
h_before, was = engine.results(tree)[mth.name].hash, c_old.enabled
mth.inputs.remove(c_old)
legacy_c = mth.inputs.new("SplattingSocketFloat_math_c", "C", identifier="c")
legacy_c.enabled = was
mth.sync_sockets()
check(not was and not next(s for s in mth.inputs if s.identifier == "c").enabled
      and engine.results(tree)[mth.name].hash == h_before, "a hidden legacy socket stays hidden, hash unchanged")
tree.nodes.remove(mth)
check(st.outputs[0].display_shape == "DIAMOND_DOT", f"Array-carrying output shape {st.outputs[0].display_shape}")
grp = bpy.data.node_groups.new("Menu Check", engine.TREE_IDNAME)
ok_types = [t for t in ("NodeSocketFloat", "NodeSocketInt", "NodeSocketBool", "NodeSocketVector", "NodeSocketColor",
                        "SplattingSocketPoints") if grp.interface.new_socket(t, in_out="INPUT", socket_type=t)]
try:
    grp.interface.new_socket("x", in_out="INPUT", socket_type="NodeSocketShader")
    shader_ok = True
except TypeError:
    shader_ok = False
check(len(ok_types) == 6 and not shader_ok, f"group socket menu: our types and Blender's values only ({ok_types})")
bpy.data.node_groups.remove(grp)
tree.nodes.remove(st)

addon.unregister()
print("RESULT:", "OK" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}", flush=True)
sys.exit(1 if FAILED else 0)
