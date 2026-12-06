"""Depth building blocks (splatting_worker/nodes/depth.py) on a synthetic scene: a camera looking at a plane."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "splatting_blender"))
sys.path.insert(0, str(REPO / "splatting_worker"))

from core import depthviz  # noqa: E402
from splatting_worker.nodes import depth as D  # noqa: E402

torch = pytest.importorskip("torch")


def camera(w=64, h=48, f=50.0, R=np.eye(3), C=np.zeros(3)):
    return dict(name="c/f.jpg", K=np.array([f, f, w / 2, h / 2]), size=(w, h), R=np.asarray(R, float),
                C=np.asarray(C, float))


def plane_depth(cam, z=2.0):
    w, h = cam["size"]
    return np.full((h, w), z, np.float32)


def test_backproject_then_render_gives_the_same_depth():
    cam = camera()
    d = plane_depth(cam, 2.0)
    rgb = np.full((48, 64, 3), 128, np.uint8)
    xyz, col = D.backproject(cam, d, rgb, stride=1, edge=0.05)
    assert len(xyz) == 64 * 48 and np.allclose(xyz[:, 2], 2.0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = D.cloud_depth(torch.from_numpy(xyz).to(dev), cam, (64, 48))
    assert np.allclose(out[out > 0], 2.0, atol=1e-5) and (out > 0).mean() > 0.95


def test_backproject_follows_the_pose():
    R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)  # world from camera: camera z looks along world +x
    cam = camera(R=R, C=[1.0, 0, 0])
    xyz, _ = D.backproject(cam, plane_depth(cam, 3.0), np.zeros((48, 64, 3), np.uint8), stride=8, edge=0.05)
    assert np.allclose(xyz[:, 0], 4.0)


def test_render_keeps_the_nearest_and_drops_background_past_an_edge():
    cam = camera()
    xyz_far, _ = D.backproject(cam, plane_depth(cam, 4.0), np.zeros((48, 64, 3), np.uint8), 1, 0.05)
    near = plane_depth(cam, 1.0)
    near[:, 32:] = 0  # the near plane covers the left half only
    xyz_near, _ = D.backproject(cam, near, np.zeros((48, 64, 3), np.uint8), 1, 0.05)
    out = D.cloud_depth(torch.from_numpy(np.concatenate([xyz_far, xyz_near])), cam, (64, 48))
    assert np.allclose(out[:, 2:30], 1.0, atol=1e-5)
    assert np.allclose(out[:, 34:62], 4.0, atol=1e-5)
    assert (out[:, 32] == 0).all()  # far cells right next to the near edge are dropped by the 3×3 front test


def test_fit_and_fill_recover_depth_from_relative():
    rng = np.random.default_rng(0)
    z = rng.uniform(1, 5, (48, 64)).astype(np.float32)
    disp = (3.0 / z - 0.1).astype(np.float32)  # relative inverse depth with an unknown scale and shift
    measured = np.where(rng.random(z.shape) < 0.05, z, 0).astype(np.float32)
    prompt, share, fit = D.depth_prompt(measured, disp)
    assert 0.03 < share < 0.07 and fit["rel_err"] < 1e-4
    lo, hi = np.percentile(z[measured > 0], [1, 99])
    assert np.allclose(prompt, np.clip(z, lo, hi), rtol=1e-3)
    assert D.depth_prompt(np.zeros_like(z), disp)[0] is None


def test_voxel_fusion_counts_frames_not_points(tmp_path):
    xyz = np.array([[0.001, 0.001, 0.001], [0.002, 0.002, 0.002], [0.5, 0.5, 0.5]], np.float32)
    rgb = np.array([[10, 20, 30], [30, 40, 50], [200, 200, 200]], np.uint8)
    files = [open(tmp_path / f"{b}.bin", "wb") for b in range(4)]
    for _ in range(3):  # three frames see the first voxel (two points each time), only one sees the other
        D.spill_voxels(files, *D.per_frame_voxels(xyz[:2], rgb[:2], 0.01))
    D.spill_voxels(files, *D.per_frame_voxels(xyz[2:], rgb[2:], 0.01))
    for f in files:
        f.close()
    parts = [D.fuse_bucket(tmp_path / f"{b}.bin", min_views=2) for b in range(4)]
    out_xyz = np.concatenate([p[0] for p in parts])
    out_rgb = np.concatenate([p[1] for p in parts])
    views = np.concatenate([p[2] for p in parts])
    assert len(out_xyz) == 1 and views[0] == 3
    assert np.allclose(out_xyz[0], 0.0015) and (out_rgb[0] == [20, 30, 40]).all()
    ijk = np.concatenate([p[3] for p in parts])
    assert (ijk == [[0, 0, 0]]).all()
    assert (D.voxel_index(D.voxel_key(np.array([[-0.015, 0.5, 2.0]]), 0.01)) == [[-2, 50, 200]]).all()


def test_depth_picture(tmp_path):
    d = np.array([[0, 1], [2, 4]], np.float32)
    rgb = depthviz.colourise(d, relative=False)
    assert (rgb[0, 0] == 0).all() and rgb[0, 1][0] > rgb[1, 1][0]  # no data black; near warmer than far
    depthviz.write_png(tmp_path / "d.png", rgb)
    cv2 = pytest.importorskip("cv2")
    back = cv2.imread(str(tmp_path / "d.png"))[..., ::-1]
    assert (back == rgb).all()


def test_colmap_array_and_average_down(tmp_path):
    d = np.arange(12, dtype=np.float32).reshape(3, 4)  # h 3, w 4
    p = tmp_path / "m.bin"
    with open(p, "wb") as f:
        f.write(b"4&3&1&")
        f.write(d.tobytes())  # column-major (w, h) = row-major (h, w) in memory
    assert (D.read_colmap_array(p) == d).all()
    big = np.zeros((40, 80), np.float32)
    big[:, :40] = 2.0  # left half measured
    small = D.average_down(big, 8)
    assert small.shape == (4, 8) and np.allclose(small[:, :4], 2.0) and (small[:, 4:] == 0).all()
    assert D.average_down(small, 256) is small


def test_merge_points(tmp_path):
    from splatting_worker.nodes.points import merge_points

    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir(), b.mkdir()
    np.savez(a / "points.npz", xyz=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.float32),
             rgb=np.full((3, 3), 10, np.uint8), error=np.array([0.5, 1.0, 1.5], np.float32),
             track=np.arange(3), views=np.array([2, 3, 4], np.int32))
    np.savez(b / "points.npz", xyz=np.array([[0, 0, 0], [0, 1, 0]], np.float32), rgb=np.full((2, 3), 20, np.uint8))
    np.savez(a / "keep.npz", values=np.array([True, False, True]))
    scale2 = np.diag([2.0, 2.0, 2.0, 1.0]).tolist()  # second input scaled ×2 (Scale node): its file units are half
    ha = dict(bake_dir=str(a), file="points.npz", coords=dict(root="r", matrix=np.eye(4).tolist()),
              keep=dict(bake_dir=str(a), groups=[dict(id="all", file="keep.npz")]))
    hb = dict(bake_dir=str(b), file="points.npz", coords=dict(root="r", matrix=scale2))
    d = merge_points([ha, hb])
    assert np.allclose(d["xyz"], [[0, 0, 0], [2, 0, 0], [0, 0, 0], [0, 2, 0]])
    assert list(d["source"]) == [0, 0, 1, 1] and (d["rgb"][2:] == 20).all()
    assert np.allclose(d["error"][:2], [0.5, 1.5]) and np.isnan(d["error"][2:]).all()
    assert list(d["views"]) == [2, 4, 0, 0] and "track" not in d


def test_votes_full_on_the_surface_empty_in_front_none_behind():
    cam = camera()
    depth = plane_depth(cam, 2.0)
    depth[:, :8] = 0  # no data on the left: no votes there
    xyz = torch.tensor([[0.0, 0.0, 2.02],  # on the surface (1 % off)
                        [0.0, 0.0, 1.0],  # in front: the frame sees past it
                        [0.0, 0.0, 3.0],  # behind the surface: hidden
                        [-1.5, 0.0, 2.0],  # projects into the no-data columns
                        [0.0, 0.0, -1.0]])  # behind the camera
    full = torch.zeros(len(xyz), dtype=torch.int32)
    empty = torch.zeros_like(full)
    for _ in range(3):
        D.frame_votes(xyz, cam, depth, full, empty, tol=0.05, free=0.1)
    assert full.tolist() == [3, 0, 0, 0, 0]
    assert empty.tolist() == [0, 3, 0, 0, 0]


def test_votes_spare_a_foreground_edge():
    cam = camera()
    depth = plane_depth(cam, 4.0)
    depth[:, :32] = 1.0  # a near surface on the left half, its edge at column 32
    full = torch.zeros(1, dtype=torch.int32)
    empty = torch.zeros_like(full)
    u = 32.5  # the first background column: the 3×3 nearest depth there is the foreground's
    xyz = torch.tensor([[(u - 32) / 50.0 * 1.0, 0.0, 1.0]])
    D.frame_votes(xyz, cam, depth, full, empty, tol=0.05, free=0.1)
    assert empty.item() == 0
