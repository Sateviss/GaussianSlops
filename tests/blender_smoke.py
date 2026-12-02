"""Headless end-to-end test of the bake engine (milestone 1) inside Blender.

    blender -b --factory-startup --python tests/blender_smoke.py -- <work dir> <media file or folder>

Builds Media → Frame scores → Pick frames → Write frames → Viewer in a .blend saved in <work dir>, bakes it,
then checks hashing (stale after a setting change, upstream bake reused), orphan detection, cancel and errors.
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
check(r["Frame scores"].state == "missing", "Frame scores starts missing")
check(r["Pick frames"].state == "waiting", "Pick frames waits for scores")
check(r["Write frames"].state == "missing", "Write frames starts missing")
for k, v in r["Media"].info.items():
    print("   media:", k, v)

# Bake the end of the chain: Frame scores must bake first, then Write frames.
t0 = time.time()
queued = engine.bake(tree, "Write frames")
check(queued == ["Frame scores", "Write frames"], f"bake plan {queued}")
runtime.run_until_idle(timeout=1800)
print(f"baked in {time.time() - t0:.0f}s", flush=True)
for j in engine.JOBS.jobs:
    print("   job", j.label, j.state, j.error, f"{j.finished - j.started:.1f}s")
s = states(tree)
check(s["Frame scores"] == "baked" and s["Write frames"] == "baked" and s["Pick frames"] == "ready", f"states after bake {s}")
r = engine.results(tree)
for k, v in r["Pick frames"].info.items():
    print("   picked:", k, v)
frames = r["Write frames"].outputs["frames"]
n_frames = sum(len(c["names"]) for c in frames["captures"])
first = frames["captures"][0]
check(n_frames > 0 and (Path(frames["bake_dir"]) / first["dir"] / first["names"][0]).is_file(), f"{n_frames} frames on disk")
picked = sum(len(c["indices"]) for c in r["Pick frames"].outputs["frames"]["captures"])
check(picked == n_frames, f"written {n_frames} == picked {picked}")
check(tree.nodes["Write frames"].last_hash == r["Write frames"].hash, "last_hash recorded")
check((work / "history.jsonl").is_file(), "history.jsonl written")

# Viewer shows a frame in a Blender image.
from splatting_blender.nodes.viewer import refresh  # noqa: E402

viewer = tree.nodes["Viewer"]
viewer.index = 3
label = refresh(viewer)
img = bpy.data.images.get("Splatting Viewer")
check(img is not None and img.size[0] > 0, f"viewer shows {label} ({tuple(img.size) if img else None})")

# Change a Pick frames setting: Write frames becomes stale, Frame scores stays baked (same hash).
fps_socket = tree.nodes["Pick frames"].inputs["fps"]
old_scores_hash = r["Frame scores"].hash
old_write_hash = r["Write frames"].hash
fps_socket.default_value = 2.0
s = states(tree)
check(s["Write frames"] == "stale" and s["Frame scores"] == "baked", f"stale after fps change {s}")
check(engine.results(tree)["Frame scores"].hash == old_scores_hash, "upstream hash unchanged")
queued = engine.bake(tree, "Write frames")
check(queued == ["Write frames"], f"only Write frames re-bakes: {queued}")
runtime.run_until_idle(timeout=900)
check(states(tree)["Write frames"] == "baked", "re-baked")
n2 = sum(len(c["names"]) for c in engine.results(tree)["Write frames"].outputs["frames"]["captures"])
check(0 < n2 < n_frames, f"fewer frames at 2 fps: {n2} < {n_frames}")

# Nothing references the 5 fps bake at 2 fps: it is an orphan.
orphans = BakeStore(work).orphans(engine.referenced_bakes())
check([o["name"] for o in orphans] == [old_write_hash], f"orphans {[o['name'] for o in orphans]}")

# Setting 5 fps again finds the 5 fps bake (no re-bake needed).
fps_socket.default_value = 5.0
check(states(tree)["Write frames"] == "baked", "5 fps bake reused when settings match it again")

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
check(r["Pick frames"].values["fps"] == 5.0 and r["Write frames"].state == "baked", "linked fps 5 reuses the bake")
value.value = 1.5
check(engine.results(tree)["Write frames"].state == "stale", "changing the driving Value makes the bake stale")
check(not next(s for s in math_node.inputs if s.identifier == "c").enabled, "Math hides its unused third input")
tree.links.remove(link)
math_node.inputs["a"].default_value = 1.0
check(engine.results(tree)["Pick frames"].values["fps"] == 5.0, "unlinked socket uses its typed value again")

# Cancel a running bake: partial folder stays, state is not baked.
fps_socket.default_value = 3.0
engine.bake(tree, "Write frames")
runtime.step()
t0 = time.time()
while states(tree)["Write frames"] != "running" and time.time() - t0 < 30:
    time.sleep(0.2)
    runtime.step()
time.sleep(2)
runtime.step()
engine.JOBS.cancel((tree.name, "Write frames"))
runtime.step()
r = engine.results(tree)
check(r["Write frames"].state in ("stale", "missing") and r["Write frames"].resumable, f"cancelled: {r['Write frames'].state}")
engine.free(tree, "Write frames")
check(not engine.results(tree)["Write frames"].resumable, "free removes the partial folder")

# Errors: a missing file is reported on the node, downstream waits.
tree.nodes["Media"].source = "FILE"
tree.nodes["Media"].filepath = str(work / "nope.mp4")
r = engine.results(tree)
check(r["Media"].state == "error" and "not found" in r["Media"].error, f"missing file error: {r['Media'].error}")
check(r["Frame scores"].state == "error", f"downstream of an error: {r['Frame scores'].state} {r['Frame scores'].error}")

# Incompatible link is flagged invalid.
bad = tree.links.new(tree.nodes["Media"].outputs["media"], tree.nodes["Pick frames"].inputs["scores"])
tree.update()
check(not bad.is_valid, "Media → Frame scores socket link is invalid")

addon.unregister()
print("RESULT:", "OK" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}", flush=True)
sys.exit(1 if FAILED else 0)
