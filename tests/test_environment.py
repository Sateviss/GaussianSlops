"""Environment from Splats: the cube → panorama remap and Blender's equirectangular layout."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "splatting_worker"))
pytest.importorskip("cv2")
from splatting_worker.nodes import environment as env  # noqa: E402


def _faces_of_directions(size: int) -> np.ndarray:
    """Each face pixel's colour = its world direction: what a perfect render of 'colour = direction' gives."""
    K = env.face_intrinsics(size)
    j, i = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    ray = np.stack([(j - K[0, 2]) / K[0, 0], (i - K[1, 2]) / K[1, 1], np.ones_like(j)], -1)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    return np.array([ray @ R for R in env.face_rotations()], np.float32)  # camera → world: Rᵀ·ray = ray·R


def test_cube_to_equirect_matches_directions():
    w, h = 1024, 512
    pano = env.cube_to_equirect(_faces_of_directions(80), w, h)
    want = env.equirect_directions(w, h)
    assert np.abs(pano - want).max() < 0.02


def test_blender_layout():
    d = env.equirect_directions(400, 200)
    np.testing.assert_allclose(d[100, 200], [1, 0, 0], atol=0.02)  # centre: +X
    np.testing.assert_allclose(d[100, 100], [0, 1, 0], atol=0.02)  # a quarter in: +Y
    assert d[0, 0, 2] > 0.99 and d[-1, 0, 2] < -0.99  # top row up, bottom row down


def test_faces_are_rotations():
    for R in env.face_rotations():
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) > 0


def test_highlight_boost():
    srgb = np.array([[[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]]], np.float32)
    lin = env.srgb_to_linear(srgb)
    out = env.boost_highlights(srgb, lin, 4.0)
    np.testing.assert_allclose(out[0, 0], lin[0, 0])
    np.testing.assert_allclose(out[0, 1], 4 * lin[0, 1])
