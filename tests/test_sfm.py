"""Unit tests for the sparse-reconstruction helpers (add-on core and worker).

Run with the worker env: tmp/worker-venv/Scripts/python -m pytest tests
"""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "splatting_blender"))
sys.path.insert(0, str(REPO / "splatting_worker"))

from core.sfm import equiv_35mm, focal_text, overlap_seconds  # noqa: E402
from splatting_worker.nodes import sfm as W  # noqa: E402


def test_equiv_35mm_phone_main_camera():
    # f ≈ 1290 px per 1920 px long side (16:9) ≈ 25 mm equivalent (diagonal convention).
    assert equiv_35mm(1290, 1080, 1920) == pytest.approx(43.27 * 1290 / np.hypot(1080, 1920), rel=1e-3)
    assert W.equiv_35mm(1290, 1080, 1920) == pytest.approx(equiv_35mm(1290, 1080, 1920))


def test_focal_text():
    assert "automatic" in focal_text(0, 1080, 1920)
    assert "1286 px" in focal_text(0.67, 1080, 1920)
    assert focal_text(0.67, None, None) == "f 0.670 × long side"


def test_overlap_seconds():
    t = np.arange(0, 30, 0.2)  # 5 fps
    assert overlap_seconds(t.tolist(), 20) == pytest.approx(4.0)
    assert overlap_seconds([None, 1.0], 20) is None


def test_camera_params_layout():
    p = W.camera_params("OPENCV", 0.5, 1080, 1920).split(",")
    assert [float(x) for x in p[:4]] == [960, 960, 540, 960] and len(p) == 8
    p = W.camera_params("SIMPLE_RADIAL", 1.0, 400, 300).split(",")
    assert [float(x) for x in p] == [400, 200, 150, 0]


def test_match_matrix_and_link_curve(tmp_path):
    db = tmp_path / "database.db"
    with closing(sqlite3.connect(db)) as con:
        con.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
        con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER)")
        con.executemany("INSERT INTO images VALUES (?, ?)", [(1, "a/0.jpg"), (2, "a/1.jpg"), (3, "b/0.jpg")])
        pair = lambda i, j: i * W.PAIR_ID_BASE + j  # noqa: E731
        con.executemany("INSERT INTO two_view_geometries VALUES (?, ?)", [(pair(1, 2), 100), (pair(2, 3), 20),
                                                                          (pair(1, 3), 0)])
        con.commit()
    M, names = W.match_matrix(db)
    assert names == ["a/0.jpg", "a/1.jpg", "b/0.jpg"]
    assert M[0, 1] == M[1, 0] == 100 and M[1, 2] == 20 and M[0, 2] == 0
    assert W.link_curve(M).tolist() == [1, 1]
    assert W.link_curve(M, min_inliers=50).tolist() == [1, 0]  # only the weak pair links b to the rest


def test_link_dir_is_a_link_and_free_keeps_the_target(tmp_path):
    import shutil

    src = tmp_path / "frames"
    src.mkdir()
    (src / "000001.jpg").write_bytes(b"x")
    dst = tmp_path / "bake" / "images" / "day" / "video"
    W.link_dir(src, dst)
    assert (dst / "000001.jpg").is_file() and (dst.is_junction() or dst.is_symlink())
    W.link_dir(src, dst)  # again: no-op
    shutil.rmtree(tmp_path / "bake")
    assert (src / "000001.jpg").is_file()


def test_link_or_copy_falls_back_to_copies(tmp_path, monkeypatch):
    src = tmp_path / "frames"
    src.mkdir()
    for n in ("a.jpg", "b.jpg", "other.txt"):
        (src / n).write_bytes(n.encode())

    def no_links(*_a):
        raise OSError(1, "Incorrect function")  # what exFAT answers

    monkeypatch.setattr(W, "link_dir", no_links)
    dst = tmp_path / "bake" / "images" / "cap"
    assert W.link_or_copy(src, dst, ["a.jpg", "b.jpg"]) == "copied"
    assert sorted(p.name for p in dst.iterdir()) == ["a.jpg", "b.jpg"]
    assert W.link_or_copy(src, dst, ["a.jpg", "b.jpg"]) == "copied"  # resumes over its own copies


def test_exif_focal_factor_matches_measured():
    from splatting_worker.nodes.exif import focal_factor

    # Galaxy S25 photos: 23 mm eq. on 4000×3000; COLMAP fitted 0.669 × long side on the sample scene.
    assert focal_factor(23, 4000, 3000) == pytest.approx(0.664, abs=0.001)


def test_exif_summary_and_groups():
    from splatting_worker.nodes.exif import group_key, summary

    a = dict(make="samsung", model="Galaxy S25", width=4000, height=3000, focal_35mm=23.0, focal_mm=5.4,
             focal_factor=0.664)
    b = dict(a, focal_35mm=69.0, focal_mm=16.0, focal_factor=1.993)
    assert group_key(a) == group_key(b)
    s = summary([a, a, b])
    assert s["focal_35mm"] == 23.0 and s["focal_factor"] == 0.664 and "varies" in s["note"]
    assert "focal_factor" not in summary([dict(make="x", width=10, height=10)])


def test_refocus_after_crop_rotate_scale():
    from splatting_worker.nodes.frames import refocus

    c = dict(exif=dict(focal_factor=0.664, focal_35mm=23.0), intrinsics=dict(model="OPENCV", focal_factor=0.7))
    # 4000×3000 → rotate (3000×4000) → scale 0.5 → 1500×2000: the long side halves with the focal: unchanged.
    refocus(c, (4000, 3000), (1500, 2000), 0.5)
    assert c["exif"]["focal_factor"] == pytest.approx(0.664) and c["intrinsics"]["focal_factor"] == pytest.approx(0.7)
    assert c["exif"]["focal_35mm"] == pytest.approx(23.0, abs=0.1)
    # Cropping 10 % off the left of a 4000-wide frame: same focal in px, shorter long side, longer equivalent.
    refocus(c, (4000, 3000), (3600, 3000), 1.0)
    assert c["exif"]["focal_factor"] == pytest.approx(0.664 * 4000 / 3600, rel=1e-5)
    assert c["exif"]["width"] == 3600 and c["exif"]["focal_35mm"] > 23.0


def test_png_is_lossless_and_jpeg_default(tmp_path):
    from splatting_worker.images import frame_ext, read_image, write_image

    assert frame_ext({}) == ".jpg" and frame_ext({"image_format": "PNG"}) == ".png"
    img = (np.random.default_rng(0).random((40, 60, 3)) * 255).astype(np.uint8)
    assert write_image(tmp_path / f"a{frame_ext({'image_format': 'PNG'})}", img, {})
    assert (read_image(tmp_path / "a.png") == img).all()
    assert write_image(tmp_path / "a.jpg", img, {"jpeg_quality": 90})
    assert not (read_image(tmp_path / "a.jpg") == img).all()


def test_transform_writes_exact_exif(tmp_path):
    from PIL import Image

    from splatting_worker.images import read_image, write_image
    from splatting_worker.nodes.exif import read_exif, transformed_exif
    from splatting_worker.nodes.frames import transform_image

    src = tmp_path / "photo.jpg"
    ex = Image.Exif()
    ex[271], ex[272], ex[274] = "samsung", "Galaxy S25", 6
    sub = ex.get_ifd(0x8769)
    sub[37386], sub[41989] = 5.4, 23
    Image.fromarray(np.zeros((300, 400, 3), np.uint8)).save(src, quality=95, exif=ex.tobytes())
    f_px = read_exif(src)["focal_factor"] * 400  # 23 mm eq. on 400×300
    s = dict(crop_left=0.1, rotate="CW90", scale=0.5)
    for ext in (".jpg", ".png"):
        img = read_image(src)
        out = transform_image(img, s)
        dst = tmp_path / f"out{ext}"
        assert write_image(dst, out, {}, exif=transformed_exif(src, (400, 300), (out.shape[1], out.shape[0]), 0.5))
        e = read_exif(dst)
        assert (e["width"], e["height"]) == (out.shape[1], out.shape[0]) == (150, 180)
        assert e["make"] == "samsung" and e["focal_mm"] == pytest.approx(5.4)
        # Exact through the crop (focal-plane resolution), unlike the whole-number 35 mm tag.
        assert e["focal_factor"] * 180 == pytest.approx(f_px * 0.5, rel=1e-4)
        with Image.open(dst) as im:
            assert im.getexif().get(274) == 1  # pixels are upright as stored


@pytest.mark.parametrize("s, size, want", [
    (dict(mode="LONG_SIDE", long_side=1920), (4000, 3000), (1920, 1440)),
    (dict(mode="LONG_SIDE", long_side=1920), (1080, 1920), (1080, 1920)),
    (dict(mode="LONG_SIDE", long_side=4000, no_enlarge=True), (1080, 1920), (1080, 1920)),
    (dict(mode="LONG_SIDE", long_side=3840, no_enlarge=False), (1080, 1920), (2160, 3840)),
    # Size, crop to fill, orientation matched: a landscape photo to a portrait target turns the target.
    (dict(mode="SIZE", width=1080, height=1920), (4000, 3000), (1920, 1080)),
    (dict(mode="SIZE", width=1080, height=1920, match_orientation=False), (4000, 3000), (1080, 1920)),
    (dict(mode="SIZE", width=1080, height=1920, crop=False), (3000, 4000), (1080, 1440)),
    # Smaller than the target and no enlarging: cropped to the target where it is larger.
    (dict(mode="SIZE", width=1000, height=1000), (1080, 800), (1000, 800)),
])
def test_resize_geometry(s, size, want):
    from core.frames import resize_geometry
    from splatting_worker.nodes.frames import resize_geometry as worker_geometry, resize_image

    plan = resize_geometry(*size, s)
    assert plan == worker_geometry(*size, s)
    assert plan[2][2:] == want
    small = tuple(max(1, v // 20) for v in size)  # the image path, on a 1/20 size copy
    k = s.get("long_side") and dict(s, long_side=max(small) * s["long_side"] // max(size))
    sm = k or dict(s, width=s["width"] // 20, height=s["height"] // 20)
    img, scale = resize_image(np.zeros((small[1], small[0], 3), np.uint8), sm)
    assert img.shape[1::-1] == resize_geometry(*small, sm)[2][2:]


def test_point_measures():
    from core.sfm import outside_box

    triangulation_angles = W.triangulation_angles

    # Two rays 90° apart, then one point seen once (no angle).
    rays = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    assert triangulation_angles(rays, np.array([2, 1])) == pytest.approx([90.0, 0.0])
    centres = np.random.default_rng(0).uniform(0, 1, (1000, 3))
    centres[0] = 1000  # one far-away camera doesn't stretch the box
    d = outside_box(np.array([[0.5, 0.5, 0.5], [3.0, 0.5, 0.5]]), centres)
    assert d[0] == 0 and d[1] == pytest.approx(2.0, abs=0.05)


def test_camera_jumps():
    from core.sfm import camera_jumps, capture_groups

    n = 200
    names = [f"dev/vid/{k:06d}.jpg" for k in range(n)] + ["dev/vid_b/000000.jpg", "dev/photos/a.jpg"]
    groups = capture_groups(names)
    assert groups == [("dev/vid", 0, n), ("dev/vid_b", n, n + 1), ("dev/photos", n + 1, n + 2)]
    c = np.zeros((n + 2, 3))
    c[:n, 0] = np.linspace(0, 10, n)  # a straight walk, scene size 10
    c[100] = [5.0, 3.0, 0.0]  # one frame 3 units off the path
    c[n + 1] = [30.0, 0.0, 0.0]  # a photo far outside the camera box
    j = camera_jumps(c, groups, {"dev/vid", "dev/vid_b"}, window=5)
    assert j[100] == pytest.approx(0.3, abs=0.03) and np.delete(j[:n], 100).max() < 0.05
    assert j[n] == 0 and j[n + 1] > 1.5


def test_tag_frame_and_upright():
    from core.coords import DISPLAY_UNALIGNED, rigid, scale_of, with_coords
    from core.sfm import auto_upright, marker_sides, parse_ids, tag_frame

    # A 0.1-wide marker lying on the floor (z = 0), printed face up, read from above: top edge along +x.
    quad = np.array([[-0.05, 0.05, 0], [0.05, 0.05, 0], [0.05, -0.05, 0], [-0.05, -0.05, 0]], float)  # TL TR BR BL
    o, R, off = tag_frame([quad + [1, 2, 0]])
    assert np.allclose(o, [1, 2, 0]) and np.allclose(R[:, 2], [0, 0, 1]) and np.allclose(R[:, 0], [1, 0, 0])
    two = [quad + [1, 2, 0], quad + [3, 2, 0.001]]
    o2, R2, off2 = tag_frame(two)
    assert np.allclose(R2[:, 2], [0, 0, 1], atol=1e-3) and off2 < 1e-3
    assert np.allclose(marker_sides(np.array([quad])), 0.1)
    assert parse_ids("3, 7 12") == [3, 7, 12] and parse_ids("") == []

    # Cameras looking along +x with image-down = −z (world up = +z); floor points at z = 0.
    wfc = np.tile(np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]]).astype(float), (5, 1, 1))
    xyz = np.random.default_rng(1).uniform([-2, -2, 0], [2, 2, 2.5], (2000, 3))
    origin, Ru = auto_upright(wfc, xyz)
    assert np.allclose(Ru[:, 2], [0, 0, 1]) and np.allclose(Ru[:, 1], [1, 0, 0]) and abs(origin[2]) < 0.1

    # Coordinates: a scaled + moved matrix keeps aliases and reports its scale.
    h = dict(type="points", hash="p1", coords=dict(root="r", matrix=np.eye(4).tolist(), aligned=False))
    m = np.diag([2.0, 2.0, 2.0, 1.0]) @ rigid([1, 0, 0], np.eye(3))
    out = with_coords(h, m, True)
    assert out["aliases"] == ["p1"] and "hash" not in out and out["coords"]["root"] == "r"
    assert scale_of(np.asarray(out["coords"]["matrix"])) == pytest.approx(2.0)
    assert np.allclose(DISPLAY_UNALIGNED[:3, :3] @ [0, -1, 0], [0, 0, 1])


def test_frame_ranges():
    from core.sfm import format_ranges, parse_ranges

    assert parse_ranges("12, 40-43 7") == [7, 12, 40, 41, 42, 43]
    assert parse_ranges("5-3, 4") == [3, 4, 5] and parse_ranges("") == []
    assert format_ranges([43, 7, 12, 40, 41, 42]) == "7, 12, 40-43" and format_ranges([]) == ""
    with pytest.raises(ValueError):
        parse_ranges("3, x")


def test_select_frames():
    from core.sfm import select_frames

    names = [f"a/{i:03d}" for i in range(6)] + [f"b/{i:03d}" for i in range(4)]
    assert select_frames(names).all()
    assert select_frames(names, every=3).nonzero()[0].tolist() == [0, 3, 6, 9]
    assert select_frames(names, every=3, offset=1).nonzero()[0].tolist() == [1, 4, 7]
    assert select_frames(names, captures={"b"}).nonzero()[0].tolist() == [6, 7, 8, 9]
    sel = np.zeros(10, bool)
    sel[[0, 1, 7]] = True
    assert select_frames(names, sel, captures={"a"}, invert=True).nonzero()[0].tolist() == [2, 3, 4, 5, 6, 7, 8, 9]
    with pytest.raises(ValueError):
        select_frames(names, captures={"c"})
