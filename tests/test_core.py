"""Unit tests for the add-on's bpy-free core and the worker runtime.

Run with the worker env: tmp/worker-venv/Scripts/python -m pytest tests
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
# The add-on package imports bpy at the top; its `core` sub-package doesn't, so import it directly.
sys.path.insert(0, str(REPO / "splatting_blender"))
# The worker package (not the repo folder of the same name, which would import as an empty namespace package).
sys.path.insert(0, str(REPO / "splatting_worker"))

from core import arrays  # noqa: E402
from core.bakes import BakeStore  # noqa: E402
from core.frames import sample_sharpest, sample_uniform, transformed_size  # noqa: E402
from core.hashing import node_hash, stable_hash  # noqa: E402
from core.jobs import JobManager  # noqa: E402
from core.media import MediaError, scan  # noqa: E402


def test_hash_ignores_key_order_and_float_noise():
    assert stable_hash({"a": 1, "b": 0.6}) == stable_hash({"b": 0.6000000238418579, "a": 1})
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})


def test_node_hash_depends_on_inputs_and_version():
    base = node_hash("t", 1, {"x": 1}, {"in": "abc"})
    assert base != node_hash("t", 2, {"x": 1}, {"in": "abc"})
    assert base != node_hash("t", 1, {"x": 1}, {"in": "abd"})
    assert base == node_hash("t", 1, {"x": 1}, {"in": "abc"})


def test_sample_sharpest_matches_notebook():
    # Notebook reference implementation (notebooks/01 sample_frames), inlined.
    def ref(times, scores, keep_fps, blur_ratio, window):
        s, t = np.asarray(scores), np.asarray(times)
        local = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(s, window // 2, mode="edge"), window), axis=1)
        sharp = s >= blur_ratio * local
        tick = np.round(t * keep_fps).astype(int)
        cand = np.flatnonzero(sharp)
        order = cand[np.lexsort((np.abs(t[cand] - tick[cand] / keep_fps), tick[cand]))]
        _, first = np.unique(tick[order], return_index=True)
        return sharp, np.sort(order[first])

    rng = np.random.default_rng(0)
    t = np.arange(3000) / 30.0
    s = rng.gamma(4.0, 50.0, size=t.size)
    sharp, kept = sample_sharpest(t, s, 5, 0.6, 31)
    rsharp, rkept = ref(t, s, 5, 0.6, 31)
    assert np.array_equal(sharp, rsharp) and np.array_equal(kept, rkept)
    assert 0.8 * 500 < len(kept) <= 501


def test_sample_time_range_and_uniform():
    t = np.arange(600) / 30.0  # 20 s
    s = np.ones_like(t)
    _, kept = sample_sharpest(t, s, 5, 0.6, 31, start=5.0, end=10.0)
    assert t[kept].min() >= 5.0 and t[kept].max() <= 10.0
    u = sample_uniform(t, 10)
    assert len(u) == 200 and np.allclose(np.diff(t[u]), 0.1, atol=1e-6)


def test_arrays_elementwise_and_domains(tmp_path):
    np.savez(tmp_path / "s.npz", scores=np.array([1.0, 2.0, 3.0]), other=np.array([4.0, 5.0]))
    baked = dict(type="array", domain="d1", hash="h1", bake_dir=str(tmp_path),
                 groups=[dict(id="a", n=3, file="s.npz", key="scores"), dict(id="b", n=2, file="s.npz", key="other")])
    res, tpl = arrays.elementwise(lambda x, y: x * y, [baked, 2.0])
    assert tpl is baked and [r.tolist() for r in res] == [[2, 4, 6], [8, 10]]
    made = arrays.make("d1", tpl["groups"], res)
    total, _ = arrays.elementwise(lambda x, y: x + y, [made, baked])
    assert [r.tolist() for r in total] == [[3, 6, 9], [12, 15]]
    assert arrays.elementwise(lambda x, y: x + y, [1.0, 2.0]) == (3.0, None)
    with pytest.raises(arrays.ArrayError):
        arrays.elementwise(lambda x, y: x + y, [made, dict(made, domain="d2")])
    written = arrays.to_files(dict(made, hash="m1"), tmp_path / "inputs")
    assert "values" not in written and [a.tolist() for a in arrays.load(dict(written, hash="m1x"))] == [[2, 4, 6], [8, 10]]
    assert arrays.summary(arrays.make("d", [{"id": "a"}], [np.array([True, False, True])])) == ["a: 2 of 3 true (67%)"]


def test_array_plot(tmp_path):
    from splatting_worker.__main__ import main as worker_main

    flags = np.ones(8000, bool)
    flags[::97] = False
    nums = np.linspace(0.0, 1.0, 7)
    nums[3] = np.nan
    yes = arrays.make("d", [{"id": "a"}], [flags])
    assert arrays.describe(yes) == "yes/no array, 1 group, 8000 values"
    two = arrays.make("d", [{"id": "a"}, {"id": "b"}], [nums, np.array([], float)])
    for i, entries in enumerate([[("", yes)], [("Ratio", dict(two, hash="h2")), ("Sharp", dict(yes, hash="h3"))]]):
        out = tmp_path / f"p{i}.png"
        spec = arrays.plot_spec([(n, dict(h, hash=h.get("hash", f"h{i}"))) for n, h in entries],
                                tmp_path / "values", out)
        assert len(spec["panels"]) == sum(len(h["groups"]) for _n, h in entries)
        (tmp_path / f"p{i}.json").write_text(json.dumps(spec))
        assert worker_main(["--plot", str(tmp_path / f"p{i}.json")]) == 0
        assert out.read_bytes()[1:4] == b"PNG"


def test_transform_frames():
    from splatting_worker.nodes.frames import transform_image

    img = np.zeros((1920, 1080, 3), np.uint8)  # portrait phone frame
    img[0, 0] = 255  # top-left pixel marks the orientation
    base = dict(crop_left=0.0, crop_right=0.0, crop_top=0.0, crop_bottom=0.0, scale=1.0, rotate="NONE")
    cases = [base, dict(base, rotate="CW90"), dict(base, crop_left=0.1, crop_bottom=0.25, scale=0.5),
             dict(base, rotate="CCW90", scale=0.333, crop_top=0.07, flip_x=True)]
    for s in cases:
        out = transform_image(img, s)
        assert (out.shape[1], out.shape[0]) == transformed_size(1080, 1920, s)
    assert transform_image(img, dict(base, rotate="CW90"))[0, -1].max() == 255  # top-left → top-right
    assert transform_image(img, dict(base, flip_x=True))[0, -1].max() == 255


def test_read_image_keeps_stored_orientation(tmp_path):
    """A photo stored landscape with EXIF "turn 90°" (orientation 6) reads as stored, like COLMAP reads it."""
    from PIL import Image
    from splatting_worker.images import read_image

    im = Image.new("RGB", (400, 300))
    exif = Image.Exif()
    exif[0x0112] = 6
    im.save(tmp_path / "p.jpg", exif=exif)
    assert read_image(tmp_path / "p.jpg").shape[:2] == (300, 400)


def test_scan_folder(tmp_path):
    (tmp_path / "cam").mkdir()
    (tmp_path / "cam" / "a.mp4").write_bytes(b"x")
    (tmp_path / "cam" / "b.jpg").write_bytes(b"x")
    (tmp_path / "cam" / "c.JPG").write_bytes(b"x")
    (tmp_path / "cam" / "notes.txt").write_text("x")
    caps = scan(str(tmp_path / "cam"))
    assert [c["id"] for c in caps] == ["cam/a", "cam/photos"]
    assert caps[1]["files"] == ["b.jpg", "c.JPG"]
    with pytest.raises(MediaError):
        scan(str(tmp_path / "missing"))


def _wait(jm, timeout=60):
    t0 = time.time()
    jm.tick()
    while jm.busy and time.time() - t0 < timeout:
        time.sleep(0.1)
        jm.tick()


def _prep(tmp_path, node_type, h, python, inputs=None, settings=None, plan=None):
    store = BakeStore(tmp_path)
    out = store.partial_dir(node_type, h)
    return lambda: dict(
        node_type=node_type, hash=h, python=python, out_dir=out, final_dir=store.final_dir(node_type, h),
        spec=dict(protocol=1, node_type=node_type, hash=h, settings=settings or {}, inputs=inputs or {},
                  plan=plan or {}, out_dir=str(out), tools={}))


def test_job_manager_runs_worker_and_finalises(tmp_path):
    """A real worker subprocess: unknown node type → failed with a message; dependents cancelled."""
    finished = []
    jm = JobManager(on_finished=finished.append)
    jm.enqueue(("t", "a"), "a", False, set(), _prep(tmp_path, "nope", "h1", sys.executable))
    jm.enqueue(("t", "b"), "b", False, {("t", "a")}, _prep(tmp_path, "nope", "h2", sys.executable))
    _wait(jm)
    a, b = jm.last(("t", "a")), jm.last(("t", "b"))
    assert a.state == "failed" and "no node type" in a.error
    assert b.state == "cancelled"
    err = json.loads((BakeStore(tmp_path).partial_dir("nope", "h1") / "error.json").read_text())
    assert err["ok"] is False
    assert [j.key for j in finished] == [("t", "a"), ("t", "b")]


def test_worker_pick_frames_writes_planned_frames(tmp_path):
    """pick_frames on a tiny synthetic clip made with OpenCV (format test only, not a capture)."""
    import cv2

    video = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(30):
        vw.write(np.full((48, 64, 3), i * 8, np.uint8))
    vw.release()
    jm = JobManager()
    cap = dict(id="dir/clip", kind="video", path=str(video), probe=dict(frame_count=30))
    plan = dict(captures=[dict(cap, indices=[0, 10, 20], times=[0.0, 0.333, 0.667])])
    jm.enqueue(("t", "w"), "w", False, set(),
               _prep(tmp_path, "pick_frames", "hw", sys.executable, {}, {"jpeg_quality": 90}, plan))
    _wait(jm)
    j = jm.last(("t", "w"))
    assert j.state == "done", j.error
    res = json.loads((BakeStore(tmp_path).final_dir("pick_frames", "hw") / "result.json").read_text())
    c = res["outputs"]["frames"]["captures"][0]
    assert c["names"] == ["000000.jpg", "000010.jpg", "000020.jpg"] and (c["width"], c["height"]) == (64, 48)
    assert (BakeStore(tmp_path).final_dir("pick_frames", "hw") / c["dir"] / "000010.jpg").is_file()
    assert not BakeStore(tmp_path).partial_dir("pick_frames", "hw").exists()


def test_job_manager_twins_share_one_bake(tmp_path):
    """Two nodes with the same type and hash queued together: one worker runs, the other waits and reuses it."""
    import cv2

    video = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(10):
        vw.write(np.full((48, 64, 3), i * 8, np.uint8))
    vw.release()
    cap = dict(id="dir/clip", kind="video", path=str(video), probe=dict(frame_count=10))
    plan = dict(captures=[dict(cap, indices=[0, 5], times=[0.0, 0.167])])
    jm = JobManager()
    for name in ("a", "b"):
        jm.enqueue(("t", name), name, False, set(),
                   _prep(tmp_path, "pick_frames", "same", sys.executable, {}, {"jpeg_quality": 90}, plan))
    _wait(jm)
    a, b = jm.last(("t", "a")), jm.last(("t", "b"))
    assert a.state == "done" and b.state == "done", (a.error, b.error)
    assert ("t", "a") in b.deps and not b.started  # b never ran a worker of its own
    assert (BakeStore(tmp_path).final_dir("pick_frames", "same") / "result.json").is_file()


def test_random_values():
    a = arrays.random_values(10000, "BOOL", 3, 0, 1, 0.1)
    assert a.dtype == np.bool_ and 0.08 < a.mean() < 0.12
    assert (a == arrays.random_values(10000, "BOOL", 3, 0, 1, 0.1)).all()  # same seed, same draw
    assert (a != arrays.random_values(10000, "BOOL", 4, 0, 1, 0.1)).any()
    f = arrays.random_values(1000, "FLOAT", 0, -2.0, 5.0, 0.5)
    assert f.min() >= -2.0 and f.max() < 5.0
    i = arrays.random_values(1000, "INT", 0, 1, 3, 0.5)
    assert set(np.unique(i)) == {1, 2, 3}
    rv = lambda mode, dist, mean, sd: arrays.random_values(20000, mode, 1, 0, 1, 0.5, dist, mean, sd)  # noqa: E731
    n = rv("FLOAT", "NORMAL", 3.0, 0.5)
    assert abs(n.mean() - 3.0) < 0.02 and abs(n.std() - 0.5) < 0.02
    x = rv("FLOAT", "EXPONENTIAL", 2.0, 0.0)
    assert x.min() >= 0 and abs(x.mean() - 2.0) < 0.06
    ln = rv("FLOAT", "LOG_NORMAL", 5.0, 0.1)
    assert ln.min() > 0 and abs(np.median(ln) - 5.0) < 0.05
    p = rv("INT", "POISSON", 4.0, 0.0)
    assert p.dtype.kind == "i" and abs(p.mean() - 4.0) < 0.06
    # uniform draws are the same with or without the distribution arguments (hashes and values stay)
    assert (arrays.random_values(50, "FLOAT", 0, -2.0, 5.0, 0.5, "UNIFORM", 9, 9)
            == arrays.random_values(50, "FLOAT", 0, -2.0, 5.0, 0.5)).all()

