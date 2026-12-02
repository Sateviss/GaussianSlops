"""gsplat CUDA kernels in the worker env: render random Gaussians and backpropagate (what training needs).

Skipped when torch has no CUDA device or gsplat's kernels are not built (tools/build_gsplat.ps1).
"""

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)
gsplat = pytest.importorskip("gsplat")


def test_rasterization_forward_backward():
    from gsplat import rasterization

    torch.manual_seed(0)
    n, w, h = 2000, 320, 240
    dev = "cuda"
    means = (torch.rand(n, 3, device=dev) - 0.5) * 2.0
    means[:, 2] += 4.0  # in front of the camera
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device=dev), dim=-1)
    scales = torch.full((n, 3), 0.03, device=dev)
    opacities = torch.full((n,), 0.8, device=dev)
    colors = torch.rand(n, 3, device=dev)
    for t in (means, scales, opacities, colors):
        t.requires_grad_(True)
    viewmats = torch.eye(4, device=dev)[None]
    K = torch.tensor([[300.0, 0, w / 2], [0, 300.0, h / 2], [0, 0, 1]], device=dev)[None]

    img, alpha, meta = rasterization(means, quats, scales, opacities, colors, viewmats, K, w, h)
    assert img.shape == (1, h, w, 3) and alpha.shape == (1, h, w, 1)
    assert float(alpha.detach().max()) > 0.5, "nothing was rendered"
    img.mean().backward()
    for name, t in (("means", means), ("colors", colors), ("opacities", opacities)):
        assert t.grad is not None and torch.isfinite(t.grad).all() and float(t.grad.abs().sum()) > 0, name


def test_selective_adam_step():
    """SelectiveAdam (visible-only updates, see CLAUDE.md lessons) has its own CUDA kernel."""
    from gsplat.optimizers import SelectiveAdam

    p = torch.nn.Parameter(torch.zeros(100, 3, device="cuda"))
    opt = SelectiveAdam([{"params": p, "lr": 0.1, "name": "p"}], eps=1e-15, betas=(0.9, 0.999))
    p.grad = torch.ones_like(p)
    visible = torch.zeros(100, dtype=torch.bool, device="cuda")
    visible[:10] = True
    opt.step(visible)
    assert float(p[:10].abs().min()) > 0 and float(p[10:].abs().max()) == 0
