"""The add-on's splat PLY reader against gsplat's own writer (`export_splats`)."""

import sys
from pathlib import Path

import numpy as np
import pytest

# The add-on package imports bpy at the top; its `core` sub-package doesn't, so import it directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "splatting_blender"))
from core import splats as splat_files  # noqa: E402

torch = pytest.importorskip("torch")
gsplat = pytest.importorskip("gsplat")


@pytest.mark.parametrize("k", [0, 15])
def test_read_matches_export(tmp_path, k):
    g = torch.Generator().manual_seed(0)
    n = 50
    means, scales = torch.randn(n, 3, generator=g), torch.randn(n, 3, generator=g) - 3
    quats, opac = torch.randn(n, 4, generator=g), torch.randn(n, generator=g)
    sh0, shN = torch.randn(n, 1, 3, generator=g), torch.randn(n, k, 3, generator=g)
    path = tmp_path / "s.ply"
    gsplat.export_splats(means, scales, quats, opac, sh0, shN, format="ply", save_to=str(path))
    assert splat_files.count(path) == n
    z = splat_files.read(path)
    np.testing.assert_allclose(z["position"], means.numpy(), rtol=1e-6)
    np.testing.assert_allclose(z["sh0"], sh0[:, 0].numpy(), rtol=1e-6)
    np.testing.assert_allclose(z["shN"], shN.numpy(), rtol=1e-6)  # (N, K, 3): coefficient-major like gsplat
    np.testing.assert_allclose(z["opacity"], torch.sigmoid(opac).numpy(), rtol=1e-5)
    np.testing.assert_allclose(z["scale"], torch.exp(scales).numpy(), rtol=1e-5)
    q = quats / quats.norm(dim=1, keepdim=True)
    np.testing.assert_allclose(z["rotation"], q.numpy(), rtol=1e-5, atol=1e-6)


def test_read_dots_matches_read(tmp_path):
    g = torch.Generator().manual_seed(1)
    n = 40
    path = tmp_path / "s.ply"
    gsplat.export_splats(torch.randn(n, 3, generator=g), torch.randn(n, 3, generator=g), torch.randn(n, 4, generator=g),
                         torch.randn(n, generator=g), torch.randn(n, 1, 3, generator=g), torch.randn(n, 15, 3, generator=g),
                         format="ply", save_to=str(path))
    full, dots = splat_files.read(path), splat_files.read_dots(path)
    np.testing.assert_allclose(dots["position"], full["position"])
    np.testing.assert_allclose(dots["opacity"], full["opacity"])
    np.testing.assert_allclose(dots["rgb"], np.clip(0.5 + splat_files.SH_C0 * full["sh0"], 0, 1), rtol=1e-6)


def test_neighbour_distances_on_a_grid():
    """Worker's KD-tree measure: on a unit grid the 6 nearest neighbours of an inner point are 1 away."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "splatting_worker"))
    from splatting_worker.nodes.points import neighbour_distances

    g = np.stack(np.meshgrid(*[np.arange(5.0)] * 3, indexing="ij"), -1).reshape(-1, 3)
    d = neighbour_distances(g, 6, chunk=17)
    inner = (g > 0).all(1) & (g < 4).all(1)
    assert np.allclose(d[inner], 1.0) and (d[~inner] >= 1.0).all()
    lone = np.vstack([g, [[50.0, 50.0, 50.0]]])
    assert neighbour_distances(lone, 6)[-1] > 40
