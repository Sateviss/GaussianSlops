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
