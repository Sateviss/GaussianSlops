import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="03 · Train Gaussian splats (gsplat)")

with app.setup(hide_code=True):
    import hashlib
    import json
    import os
    import sys
    import threading
    import time
    import traceback
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from types import SimpleNamespace

    import cv2
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import pycolmap
    import torch
    import torch.nn.functional as F
    import trimesh
    import viser
    from plotly.subplots import make_subplots
    from scipy.spatial import cKDTree

    # gsplat compiles its CUDA kernels on first use (≈ 2 min, cached in ~/.cache/torch_extensions). That needs
    # ninja (in this venv), nvcc (/usr/local/cuda) and the Python headers (apt package python3.12-dev).
    # The arch list must stay the same between runs, otherwise the cached build is redone.
    os.environ["PATH"] = f"{Path(sys.executable).parent}:/usr/local/cuda/bin:{os.environ['PATH']}"
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "{}.{}".format(*torch.cuda.get_device_capability()))
    from gsplat import DefaultStrategy, MCMCStrategy, export_splats, rasterization
    from gsplat.optimizers import SelectiveAdam

    SH_C0 = 0.28209479177387814  # degree-0 spherical-harmonics constant (colour = SH_C0 · sh0 + 0.5)

    # Trainers live here, outside the cells, so training keeps running in its own thread while cells rerun
    # (one per run folder; only one at a time holds the GPU).
    TRAINERS = {}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Train Gaussian splats (gsplat)

    Starts from the points exported in notebook 02 (step 6) and optimises 3D Gaussians so that, rendered
    through each COLMAP camera, they reproduce that frame. The training loop is written out below (gsplat
    only supplies the rasteriser and the densification strategies).

    Training runs in a background thread, so the notebook stays usable: section 4 shows any frame next to the
    render of the current state, refreshed every few seconds. **Stop** saves a checkpoint; **Start** again resumes.
    Output per run: `<dataset>/gsplat/<init points>_<hash>/` with `splats.ply` (opens in SuperSplat or any
    3DGS viewer), `ckpt.pt` and `metrics.json`.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Helpers
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Short hash of a settings dict, used in output folder names: new settings → new folder, never stale results.
    """)


@app.function(hide_code=True)
def short_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Writes `runs/<step>.json` and appends to `runs/history.jsonl` (same format as notebooks 01–02).
    """)


@app.function(hide_code=True)
def log_step(scene_dir: Path, step: str, params: dict, result: dict) -> None:
    runs = Path(scene_dir) / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    rec = dict(step=step, time=time.strftime("%Y-%m-%d %H:%M:%S"), params=params, result=result)
    (runs / f"{step}.json").write_text(json.dumps(rec, indent=2, default=str))
    with open(runs / "history.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads and saves this scene's UI settings in `data/<scene>/settings.json`, so they come back after a restart.
    """)


@app.function(hide_code=True)
def load_settings(scene_dir, section: str) -> dict:
    f = Path(scene_dir) / "settings.json"
    return json.loads(f.read_text()).get(section, {}) if f.exists() else {}


@app.function(hide_code=True)
def save_settings(scene_dir, section: str, values: dict) -> None:
    f = Path(scene_dir) / "settings.json"
    data = json.loads(f.read_text()) if f.exists() else {}
    if data.get(section) != values:
        data[section] = values
        f.write_text(json.dumps(data, indent=2, default=str))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads an image as RGB at a given size (OpenCV reads BGR; area filter for downscaling).
    """)


@app.function(hide_code=True)
def read_rgb(path, size=None) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    if size is not None and (img.shape[1], img.shape[0]) != tuple(size):
        img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
    return img


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads a cut-out mask from notebook 02 (step 5; COLMAP's format, black = ignore) at the training size. Returns True where the pixel trains, or None when the frame has no mask file (nothing masked).
    """)


@app.function(hide_code=True)
def read_mask(path, size) -> np.ndarray | None:
    if not Path(path).exists():  # no cut-out covers this frame (normal; cv2 would print a warning)
        return None
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if (m.shape[1], m.shape[0]) != tuple(size):
        m = cv2.resize(m, tuple(size), interpolation=cv2.INTER_NEAREST)
    return m > 127


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Replaces the masked pixels of a render with the photo's, so they add no loss and no gradient (cut-outs from notebook 02, step 5). No mask = unchanged.
    """)


@app.function(hide_code=True)
def apply_mask(img: torch.Tensor, gt: torch.Tensor, mask: np.ndarray | None) -> torch.Tensor:
    if mask is None:
        return img
    return torch.where(torch.from_numpy(mask).cuda(non_blocking=True)[..., None], img, gt)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads one training frame from disk at its training size, with its mask (cut-out and mirror masks ANDed; None = nothing masked). Frames are read as needed, not kept in RAM: 7000 frames at 1600 px would take ≈ 30 GB. The training loop reads a few frames ahead in background threads (as gsplat's own trainer does with its data loader), so this costs no training time.
    """)


@app.function(hide_code=True)
def load_frame(T, i: int) -> tuple[np.ndarray, np.ndarray | None]:
    v = T.views[i]
    img, mask = read_rgb(T.dataset / "images" / v.name, (v.w, v.h)), None
    for d in T.mask_dirs:
        m = read_mask(d / f"{v.name}.png", (v.w, v.h))
        mask = m if mask is None else mask if m is None else mask & m
    return img, mask


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Keep-out behind mirrors (notebook 01, step 8b): which Gaussians sit behind a mirror's glass, where the cameras that see the mirror look through it. Those are the ones imitating the reflection; the training fades them out, so the mirror has to be painted on its surface instead (a soft reflection, no room behind the glass).
    """)


@app.function(hide_code=True)
@torch.no_grad()
def behind_mirrors(means: torch.Tensor, planes: list, margin: float = 0.03, chunk: int = 1 << 17) -> torch.Tensor:
    """True per Gaussian centre that lies more than `margin` × the mirror's longer side behind the glass (the glass
    surface itself stays) and that one of the recorded cameras seeing the mirror (≤ 64 per mirror) would see
    through the rectangle. `planes` from `mirrors.json`: position, axes, normal (reflecting side), size, viewers."""
    hit = torch.zeros(len(means), dtype=torch.bool, device=means.device)
    f = lambda x: torch.as_tensor(x, dtype=means.dtype, device=means.device)
    for p in planes:
        if not p["viewers"]:
            continue
        o, n, u, v, half = f(p["position"]), f(p["normal"]), f(p["axes"][0]), f(p["axes"][1]), f(p["size"]) / 2
        C = f(p["viewers"]) - o
        dc, cu, cv = C @ n, C @ u, C @ v  # cameras are on the reflecting side: dc > 0
        cand = torch.nonzero((means - o) @ n < -margin * 2 * half.max()).squeeze(1)
        for s in range(0, len(cand), chunk):
            idx = cand[s:s + chunk]
            P = means[idx] - o
            pd, pu, pv = (P @ n)[:, None], (P @ u)[:, None], (P @ v)[:, None]
            t = dc / (dc - pd)  # where the line camera → Gaussian crosses the glass's plane
            hit[idx] |= (((cu + t * (pu - cu)).abs() <= half[0]) & ((cv + t * (pv - cv)).abs() <= half[1])).any(1)
    return hit


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    One entry per registered image: its training size (long side capped), the camera matrix scaled to that size, the world → camera matrix, and whether it is held out for evaluation.
    """)


@app.function(hide_code=True)
def make_views(rec, long_side: int, test_every: int, captures=None) -> list:
    """Training views from a COLMAP model (PINHOLE cameras after notebook 01's undistortion). Images larger than
    `long_side` are trained downscaled; the intrinsics are scaled with them. Every `test_every`-th image (sorted
    by name) is held out for evaluation, as in the 3DGS papers (0 = none). `captures`: only images from these
    capture folders (the image name without the file name, e.g. `scene_day2/20261201_112416`); None = all."""
    views = []
    ids = sorted(rec.reg_image_ids(), key=lambda i: rec.image(i).name)
    if captures is not None:
        ids = [i for i in ids if rec.image(i).name.rpartition("/")[0] in captures]
    for k, i in enumerate(ids):
        im = rec.image(i)
        cam = rec.camera(im.camera_id)
        s = min(1.0, long_side / max(cam.width, cam.height))
        w, h = round(cam.width * s), round(cam.height * s)
        K = cam.calibration_matrix().astype(np.float32)
        K[0] *= w / cam.width
        K[1] *= h / cam.height
        viewmat = np.eye(4, dtype=np.float32)
        viewmat[:3] = im.cam_from_world().matrix()
        views.append(SimpleNamespace(name=im.name, idx=k, w=w, h=h, K=K, viewmat=viewmat,
                                     center=im.projection_center(), test=test_every > 0 and k % test_every == 0))
    return views


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    SSIM (structural similarity, Gaussian 11×11 window): the second term of the standard 3DGS loss, it rewards matching local contrast and structure rather than only per-pixel colour.
    """)


@app.function(hide_code=True)
def ssim(x: torch.Tensor, y: torch.Tensor, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Mean SSIM of two [1, C, H, W] images in 0..1."""
    g = torch.exp(-((torch.arange(size, device=x.device) - size // 2) ** 2) / (2 * sigma**2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :]).expand(x.shape[1], 1, size, size).contiguous()
    blur = lambda t: F.conv2d(t, win, padding=size // 2, groups=x.shape[1])
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))).mean()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Turns the starting points into Gaussians: position = point, size = distance to its 3 nearest neighbours (so neighbouring splats just touch), colour = point colour, random rotation, same opacity for all.
    """)


@app.function(hide_code=True)
def init_splats(xyz: np.ndarray, rgb: np.ndarray, sh_degree: int, opacity: float, scale_mult: float):
    """Trainable Gaussian parameters (gsplat's layout: log scales, logit opacities, SH colour coefficients)."""
    d, _ = cKDTree(xyz).query(xyz, k=4, workers=-1)
    dist = np.sqrt((d[:, 1:] ** 2).mean(1)).clip(1e-7) * scale_mult
    n = len(xyz)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    return torch.nn.ParameterDict({
        "means": t(xyz),
        "scales": torch.log(t(dist))[:, None].repeat(1, 3),
        "quats": F.normalize(torch.rand(n, 4), dim=-1),
        "opacities": torch.logit(torch.full((n,), opacity)),
        "sh0": ((t(rgb) / 255 - 0.5) / SH_C0)[:, None, :],
        "shN": torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3),
    }).cuda()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Turns a frame's 9 learned pose-correction numbers into a 4×4 matrix (camera poses refined during training, as in gsplat's example trainer).
    """)


@app.function(hide_code=True)
def pose_correction(delta: torch.Tensor) -> torch.Tensor:
    """[..., 9] → [..., 4, 4] correction applied as `correction @ viewmat` (in the camera's own frame), as in
    gsplat's example trainer (`pose_opt`): a translation (3 numbers, metres) and a rotation in the 6D form of
    Zhou et al. (two vectors made orthonormal by Gram–Schmidt), added to the identity so all zeros = no change."""
    t = delta[..., :3]
    r = delta[..., 3:] + delta.new_tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    b1 = torch.nn.functional.normalize(r[..., :3], dim=-1)
    b2 = torch.nn.functional.normalize(r[..., 3:] - (b1 * r[..., 3:]).sum(-1, keepdim=True) * b1, dim=-1)
    R = torch.stack([b1, b2, torch.linalg.cross(b1, b2, dim=-1)], -2)
    bottom = delta.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(*delta.shape[:-1], 1, 4)
    return torch.cat([torch.cat([R, t[..., None]], -1), bottom], -2)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Builds everything the training loop needs: Gaussians, one Adam optimiser per parameter (learning rates from gsplat's reference trainer), the position learning-rate decay, the densification strategy, and (if switched on) the per-frame pose corrections with their own optimiser.
    """)


@app.function(hide_code=True)
def make_trainer(cfg: dict, views: list, params, scene_scale: float, run_dir: Path, scene_dir: Path,
                 dataset: Path) -> SimpleNamespace:
    """Trainer state shared between the training thread and the notebook cells. Learning rates as in gsplat's
    simple_trainer (batch size 1); positions decay to 1 % over the run. A fine-tune (`finetune`: start from
    cleaned splats) keeps positions at that final 1 % all run, so the learned splats don't drift."""
    start = 0.01 if cfg.get("finetune") else 1.0
    lrs = dict(means=1.6e-4 * scene_scale * start, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20)
    # SelectiveAdam (gsplat, from Taming 3DGS) updates only the Gaussians visible in the current frame. Plain Adam
    # also moves the off-screen ones (momentum, and Adam rescales the small MCMC penalties to full-size steps); in a
    # room walk-through most Gaussians are off-screen most of the time, so they fade and the scene turns to haze.
    adam = (lambda groups: SelectiveAdam(groups, eps=1e-15, betas=(0.9, 0.999))) if cfg.get("visible_adam", True) \
        else (lambda groups: torch.optim.Adam(groups, eps=1e-15))
    optimizers = {k: adam([{"params": params[k], "lr": lr, "name": k}]) for k, lr in lrs.items()}
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=(0.01 / start) ** (1 / cfg["steps"]))
    if cfg["strategy"] == "mcmc":
        strategy = MCMCStrategy(cap_max=int(cfg["cap_max"] * 1e6), refine_stop_iter=int(cfg["steps"] * 25 / 30))
        state = strategy.initialize_state()
    else:
        strategy = DefaultStrategy(refine_stop_iter=cfg["steps"] // 2)
        state = strategy.initialize_state(scene_scale=scene_scale)
    strategy.check_sanity(params, optimizers)
    pose_adjust = pose_optimizer = None
    if cfg.get("pose_opt"):  # one 9-number correction per frame (see pose_correction), starting at "no change"
        pose_adjust = torch.nn.Embedding(len(views), 9, sparse=True).cuda()
        torch.nn.init.zeros_(pose_adjust.weight)
        # SparseAdam steps only the frame just trained (each frame comes up only a few times per run; plain Adam's
        # momentum would keep moving the others, the same problem SelectiveAdam fixes for the Gaussians).
        pose_optimizer = torch.optim.SparseAdam(list(pose_adjust.parameters()), lr=cfg["pose_opt_lr"])
    return SimpleNamespace(
        cfg=cfg, views=views, params=params, optimizers=optimizers, scheduler=scheduler, strategy=strategy,
        state=state, scene_scale=scene_scale, run_dir=run_dir, scene_dir=scene_dir, dataset=dataset,
        step=0, sh_now=cfg["sh_degree"] if cfg.get("finetune") else 0, history=[], evals=[], last=None, phase="ready", error=None,
        # cut-out masks (notebook 02, step 5) and, in mirror mask mode, mirror masks (notebook 01): read per frame
        mask_dirs=[dataset / "masks" / cfg[k] for k, on in (("masks", cfg.get("masks")),
                                                           ("mirrors", cfg.get("mirror_mode") == "mask")) if on],
        keepout=None, keepout_removed=0, pose_adjust=pose_adjust, pose_optimizer=pose_optimizer,
        seconds=0.0, lock=threading.Lock(), stop=threading.Event(), thread=None,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Renders the Gaussians through one view (gsplat's rasteriser). Training frames use their learned pose correction if pose refinement is on. Returns the image [H, W, 3] and gsplat's bookkeeping that the densification strategy reads.
    """)


@app.function(hide_code=True)
def render(T, v):
    p = T.params
    K = torch.as_tensor(v.K, device="cuda")[None]
    viewmat = torch.as_tensor(v.viewmat, device="cuda")[None]
    if getattr(T, "pose_adjust", None) is not None and not v.test:  # learned pose correction (training frames only)
        viewmat = pose_correction(T.pose_adjust(torch.tensor([v.idx], device="cuda"))) @ viewmat
    img, _, info = rasterization(
        p["means"], p["quats"], torch.exp(p["scales"]), torch.sigmoid(p["opacities"]),
        torch.cat([p["sh0"], p["shN"]], 1), viewmat, K, v.w, v.h, sh_degree=T.sh_now, packed=False,
        rasterize_mode="antialiased" if T.cfg["antialiased"] else "classic",
    )
    return img[0], info


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Mean PSNR over (up to 30 of) the held-out views: frames the training never sees, so this measures how well the splats generalise to new viewpoints, not how well they memorise. They keep COLMAP's poses (pose refinement only learns training frames, as in gsplat), so with refinement on the number isn't strictly comparable to a run without.
    """)


@app.function(hide_code=True)
@torch.no_grad()
def evaluate(T) -> float | None:
    test = [i for i, v in enumerate(T.views) if v.test]
    if not test:
        return None
    test = test[:: max(1, len(test) // 30)]
    psnrs = []
    for i in test:
        img, _ = render(T, T.views[i])
        gt_np, mask = load_frame(T, i)
        gt = torch.from_numpy(gt_np).cuda().float() / 255
        img = apply_mask(img, gt, mask)
        psnrs.append(float(-10 * torch.log10(((img.clamp(0, 1) - gt) ** 2).mean())))
    return float(np.mean(psnrs))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Saves the run: `ckpt.pt` (everything needed to resume), `splats.ply` (standard 3DGS format) and `metrics.json`, and logs it to `runs/train.json`.
    """)


@app.function(hide_code=True)
def save_run(T) -> None:
    T.run_dir.mkdir(parents=True, exist_ok=True)
    with T.lock:
        p = {k: v.detach() for k, v in T.params.items()}
        torch.save(dict(
            step=T.step, seconds=T.seconds, cfg=T.cfg, params=p, history=T.history, evals=T.evals,
            optimizers={k: o.state_dict() for k, o in T.optimizers.items()},
            scheduler=T.scheduler.state_dict(), strategy_state=T.state,
        ) | (dict(pose_adjust=T.pose_adjust.state_dict(), pose_optimizer=T.pose_optimizer.state_dict())
             if getattr(T, "pose_adjust", None) is not None else {}), T.run_dir / "ckpt.pt")
        export_splats(p["means"], p["scales"], p["quats"], p["opacities"], p["sh0"], p["shN"],
                      format="ply", save_to=str(T.run_dir / "splats.ply"))
    result = dict(run_dir=str(T.run_dir), step=T.step, gaussians=len(p["means"]), minutes=round(T.seconds / 60, 1),
                  test_psnr=T.evals[-1][1] if T.evals else None) | (
        dict(keepout_removed=T.keepout_removed) if getattr(T, "keepout", None) else {})
    if getattr(T, "pose_adjust", None) is not None:  # how far the training frames' poses moved
        with torch.no_grad():
            D = pose_correction(T.pose_adjust.weight[[v.idx for v in T.views if not v.test]])
            mm = (D[:, :3, 3].norm(dim=-1) * 1000).cpu().numpy()
            deg = torch.rad2deg(torch.arccos(((D[:, 0, 0] + D[:, 1, 1] + D[:, 2, 2] - 1) / 2).clamp(-1, 1))).cpu().numpy()
        result |= dict(pose_shift_mm=[round(float(np.percentile(mm, q)), 2) for q in (50, 95)],
                       pose_turn_deg=[round(float(np.percentile(deg, q)), 3) for q in (50, 95)])
    (T.run_dir / "metrics.json").write_text(json.dumps(result | dict(history=T.history, evals=T.evals)))
    log_step(T.scene_dir, "train", T.cfg | dict(dataset=str(T.dataset)), result)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Rebuilds a trainer from `ckpt.pt` (after a restart), so the results show again and **Start** continues where it stopped.
    """)


@app.function(hide_code=True)
def load_run(ckpt_path: Path, views: list, scene_dir: Path, dataset: Path) -> SimpleNamespace:
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in ck["params"].items()})
    T = make_trainer(ck["cfg"], views, params, ck["cfg"]["scene_scale"], ckpt_path.parent, scene_dir, dataset)
    for k, o in T.optimizers.items():
        o.load_state_dict(ck["optimizers"][k])
    T.scheduler.load_state_dict(ck["scheduler"])
    if T.pose_adjust is not None and "pose_adjust" in ck:
        T.pose_adjust.load_state_dict(ck["pose_adjust"])
        T.pose_optimizer.load_state_dict(ck["pose_optimizer"])
    T.state = ck["strategy_state"]
    T.step, T.seconds, T.history, T.evals = ck["step"], ck["seconds"], ck["history"], ck["evals"]
    T.sh_now = T.cfg["sh_degree"] if T.cfg.get("finetune") else min(T.step // 1000, T.cfg["sh_degree"])
    T.phase = "finished" if T.step >= T.cfg["steps"] else "stopped"
    return T


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The training loop (runs in a background thread). Per step: one random training frame (each frame once per epoch), render, masked pixels (cut-outs, and mirrors in mask mode) replaced by the photo's, loss = 0.8 · L1 + 0.2 · (1 − SSIM) (+ the MCMC regularisers), backward, Adam step (and this frame's pose correction, if on), every 100 steps (mirror keep-out mode) Gaussians behind a mirror's glass made transparent, then the strategy adds/removes Gaussians. The lock lets the notebook render previews between steps.
    """)


@app.function(hide_code=True)
def train(T) -> None:
    cfg = T.cfg
    try:
        if cfg.get("mirror_mode") == "keepout" and getattr(T, "keepout", None) is None:
            T.keepout = json.loads((T.dataset / "masks" / cfg["mirrors"] / "mirrors.json").read_text())["planes"]
        train_ids = [i for i, v in enumerate(T.views) if not v.test]
        T.phase, order, ahead, t0 = "training", [], [], time.time() - T.seconds
        pool = ThreadPoolExecutor(4)  # reads the next frames from disk while the GPU trains (cv2 releases the GIL)
        while T.step < cfg["steps"] and not T.stop.is_set():
            while len(ahead) < 8:
                if not order:
                    order = list(np.random.permutation(train_ids))
                j = order.pop()
                ahead.append((j, pool.submit(load_frame, T, j)))
            i, fut = ahead.pop(0)
            gt_np, mask = fut.result()
            gt = torch.from_numpy(gt_np).cuda(non_blocking=True).float() / 255
            with T.lock:
                T.sh_now = cfg["sh_degree"] if cfg.get("finetune") else min(T.step // 1000, cfg["sh_degree"])  # one more SH band every 1000 steps
                img, info = render(T, T.views[i])
                img = apply_mask(img, gt, mask)  # cut-outs: no loss there
                l1 = (img - gt).abs().mean()
                loss = 0.8 * l1 + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
                if cfg["strategy"] == "mcmc":  # MCMC's regularisers (gsplat default 0.01): unneeded Gaussians fade
                    loss = loss + cfg.get("opacity_reg", 0.01) * torch.sigmoid(T.params["opacities"]).mean() \
                        + cfg.get("scale_reg", 0.01) * torch.exp(T.params["scales"]).mean()
                else:
                    T.strategy.step_pre_backward(T.params, T.optimizers, T.state, T.step, info)
                loss.backward()
                visible = (info["radii"] > 0).all(-1).any(0)  # Gaussians that landed in this frame
                for opt in T.optimizers.values():
                    opt.step(visible) if cfg.get("visible_adam", True) else opt.step()
                    opt.zero_grad(set_to_none=True)
                if getattr(T, "pose_optimizer", None) is not None:  # this frame's pose correction
                    T.pose_optimizer.step()
                    T.pose_optimizer.zero_grad(set_to_none=True)
                T.scheduler.step()
                if getattr(T, "keepout", None) and T.step % 100 == 0:  # before the strategy's refinement (every 100 steps)
                    bad = behind_mirrors(T.params["means"], T.keepout)
                    T.params["opacities"].data[bad] = -9.2  # sigmoid ≈ 1e-4: dead, so MCMC relocates / Default prunes it
                    T.keepout_removed = getattr(T, "keepout_removed", 0) + int(bad.sum())
                if cfg["strategy"] == "mcmc":
                    T.strategy.step_post_backward(T.params, T.optimizers, T.state, T.step, info,
                                                  lr=T.scheduler.get_last_lr()[0])
                else:
                    T.strategy.step_post_backward(T.params, T.optimizers, T.state, T.step, info, packed=False)
            T.step += 1
            T.last = i
            T.seconds = time.time() - t0
            if T.step % 10 == 0:
                mse = float(((img.detach().clamp(0, 1) - gt) ** 2).mean())
                T.history.append((T.step, loss.item(), -10 * np.log10(mse), len(T.params["means"]), T.seconds))
            if T.step % cfg["eval_every"] == 0 or T.step == cfg["steps"]:
                with T.lock:
                    psnr = evaluate(T)
                if psnr is not None:
                    T.evals.append((T.step, psnr))
            if T.step % 5000 == 0:
                save_run(T)
        pool.shutdown(cancel_futures=True)
        T.phase = "saving"
        save_run(T)
        T.phase = "finished" if T.step >= cfg["steps"] else "stopped"
    except Exception:
        T.error = traceback.format_exc()
        T.phase = "failed"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads only the Gaussian parameters from a run's `ckpt.pt` (memory-mapped, so the optimiser state stays on disk) onto the CPU, leaving the GPU to training.
    """)


@app.function(hide_code=True)
def load_splat_params(ckpt_path: Path) -> tuple[dict, int]:
    """Gaussian parameters (gsplat layout: log scales, logit opacities, SH) and the step they were saved at."""
    ck = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
    return {k: v.detach().clone() for k, v in ck["params"].items()}, int(ck["step"])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Chat §19's isolation measure: each Gaussian's mean distance to its k nearest neighbours (KD-tree on all CPU cores, queried in chunks to keep RAM low).
    """)


@app.function(hide_code=True)
def isolation_scores(xyz: np.ndarray, k: int, chunk: int = 500_000) -> np.ndarray:
    tree = cKDTree(xyz)
    out = np.empty(len(xyz), np.float32)
    for s in mo.status.progress_bar(range(0, len(xyz), chunk), title=f"Distances to {k} nearest neighbours"):
        d, _ = tree.query(xyz[s:s + chunk], k=k + 1, workers=-1)  # k neighbours + the point itself
        out[s:s + chunk] = d[:, 1:].mean(1)
    return out


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads a 3DGS PLY written by gsplat back into its parameter layout (memory-mapped), so cleaned files can be exported too.
    """)


@app.function(hide_code=True)
def read_splat_ply(path: Path) -> dict:
    """A binary 3DGS PLY (as gsplat's `export_splats` writes it: x y z, f_dc_*, f_rest_* (per colour channel),
    opacity, scale_*, rot_*) back into gsplat's parameter layout. Memory-mapped, so only what is used is read."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
    lines = header.decode().splitlines()
    n = int(next(l for l in lines if l.startswith("element vertex")).split()[-1])
    props = [l.split()[-1] for l in lines if l.startswith("property")]
    assert all(l.split()[1] == "float" for l in lines if l.startswith("property")), "only float PLYs"
    a = np.memmap(path, np.float32, "r", offset=len(header), shape=(n, len(props)))
    col = {p: i for i, p in enumerate(props)}
    cols = lambda prefix: [col[p] for p in props if p.startswith(prefix)]
    t = lambda idx: torch.from_numpy(np.ascontiguousarray(a[:, idx]))
    rest = cols("f_rest_")
    return dict(means=t([col["x"], col["y"], col["z"]]), sh0=t(cols("f_dc_"))[:, None, :],
                shN=t(rest).view(n, 3, len(rest) // 3).transpose(1, 2).contiguous(),
                opacities=t(col["opacity"]), scales=t(cols("scale_")), quats=t(cols("rot_")))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Rotates the Gaussians: centres, orientations, and the view-dependent colour (SH), which gsplat cannot rotate itself, so the SH rotation is fitted with gsplat's own SH evaluation.
    """)


@app.function(hide_code=True)
def rotate_splats(p: dict, R: np.ndarray, t=(0.0, 0.0, 0.0)) -> dict:
    """Rotates Gaussians about the origin by R (then shifts by t): centres, orientations and view-dependent
    colour. gsplat has no SH rotation, so the rotation of the SH coefficients is fitted with gsplat's own SH
    evaluation: for random directions d, basis(Rᵀd) = M·basis(d), solved by least squares (exact to float
    precision, same conventions as training). Imports are local so adding this didn't re-run the setup cell."""
    from gsplat import spherical_harmonics
    from scipy.spatial.transform import Rotation

    Rt = torch.as_tensor(np.asarray(R), dtype=torch.float32)
    x, y, z, w = Rotation.from_matrix(np.asarray(R)).as_quat()  # scipy is xyzw, gsplat wxyz
    w2, x2, y2, z2 = p["quats"].unbind(-1)
    quats = torch.stack([w * w2 - x * x2 - y * y2 - z * z2, w * x2 + x * w2 + y * z2 - z * y2,
                         w * y2 - x * z2 + y * w2 + z * x2, w * z2 + x * y2 - y * x2 + z * w2], -1)
    out = dict(p, means=p["means"] @ Rt.T + torch.as_tensor(t, dtype=torch.float32), quats=quats)
    K = p["shN"].shape[1] + 1
    if K > 1:
        deg, eye = int(round(K ** 0.5)) - 1, torch.eye(K, device="cuda")
        d = F.normalize(torch.randn(4096, 3, device="cuda"), dim=-1)
        basis = lambda dirs: torch.stack([spherical_harmonics(
            deg, dirs, eye[i].view(1, K, 1).expand(len(dirs), K, 3).contiguous())[:, 0] for i in range(K)], 1)
        B = basis(d)
        X = torch.linalg.lstsq(B, basis(d @ Rt.cuda())).solution  # X = Mᵀ; new coefficients c' = X·c
        assert torch.allclose(B @ X, basis(d @ Rt.cuda()), atol=1e-4), "SH rotation fit failed"
        c = torch.cat([p["sh0"], p["shN"]], 1)
        c = torch.cat([torch.einsum("ji,nic->njc", X.cpu(), c[s:s + 1_000_000]) for s in range(0, len(c), 1_000_000)])
        out |= dict(sh0=c[:, :1].contiguous(), shN=c[:, 1:].contiguous())
    return out


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The rotation for a target convention: scene (+Z up) → the viewer's up axis, then a turn about that axis.
    """)


@app.function(hide_code=True)
def orientation_matrix(preset: str, yaw_deg: float) -> np.ndarray:
    """Scene (+Z up, metres) → the target convention ("-y", "+z" or "+y" up), then `yaw_deg` about the target's up axis."""
    from scipy.spatial.transform import Rotation

    R = Rotation.from_euler("x", {"-y": 90, "+z": 0, "+y": -90}[preset], degrees=True)
    up = R.apply([0.0, 0.0, 1.0])
    return (Rotation.from_rotvec(np.deg2rad(yaw_deg) * up) * R).as_matrix()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1 · Dataset and starting points
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Finds the undistorted datasets written by notebook 01 (step 10), newest first.
    """)


@app.cell(hide_code=True)
def _():
    data_root = mo.notebook_dir().parent / "data"
    datasets = sorted(
        (p.parents[2] for p in data_root.glob("*/undistorted/*/sparse/0/images.bin")),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    mo.stop(not datasets, mo.callout(mo.md(
        f"No undistorted dataset under `{data_root}` yet → run notebook 01 up to step 10 (**Undistort for gsplat**)."
    ), kind="warn"))
    dataset_in = mo.ui.dropdown(
        {f"{p.parent.parent.name} / {p.name}": p for p in datasets},
        value=f"{datasets[0].parent.parent.name} / {datasets[0].name}", label="Undistorted dataset (newest first)",
    )
    dataset_in
    return (dataset_in,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Loads the dataset's COLMAP model and lists the point files exported by notebook 02 (step 6), plus the plain COLMAP points as a fallback, and the cleaned splats of earlier runs (section 6) to fine-tune.
    """)


@app.cell(hide_code=True)
def _(dataset_in):
    dataset = dataset_in.value
    scene_dir = dataset.parent.parent
    rec = pycolmap.Reconstruction(dataset / "sparse" / "0")
    _plys = sorted((dataset / "init_points").glob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    # Cleaned splats (section 6) of earlier runs: fine-tune them instead of starting from points.
    _clean = sorted((dataset / "gsplat").glob("*/splats_clean_*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    _opts = {p.name: p for p in _plys} | {"COLMAP points only (sparse/0)": None} | {
        f"Fine-tune cleaned splats: {p.parent.name} / {p.name}": p for p in _clean}
    _saved = load_settings(scene_dir, "train").get("init")
    init_in = mo.ui.dropdown(_opts, value=_saved if _saved in _opts else next(iter(_opts)),
                             label="Starting points, or cleaned splats to fine-tune (newest first)")
    mo.vstack([
        mo.md(f"**{rec.num_reg_images()}** images, **{rec.num_points3D():,}** COLMAP points."),
        init_in,
        mo.md("" if _plys else "_No exported points yet: export them in notebook 02, step 6._"),
    ])
    return dataset, init_in, rec, scene_dir


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads the chosen starting points and shows where they came from (the `.json` written next to the export; for cleaned splats all their Gaussian parameters, to fine-tune), and offers the cut-out masks from notebook 02 (step 5) and the mirror planes from notebook 01 (step 8b): by default the ones recorded with the export (for a fine-tune, the ones its run used). Mirrors per run: off, mask their pixels, or keep splats out from behind the glass.
    """)


@app.cell(hide_code=True)
def _(dataset, init_in, rec, scene_dir):
    _meta = {}
    init_sh = None  # SH degree of cleaned splats (fine-tune), None for points
    if init_in.value is not None and init_in.value.name.startswith("splats_clean_"):
        _sp = read_splat_ply(init_in.value)
        init_xyz = _sp["means"].numpy()
        init_rgb = ((_sp["sh0"][:, 0].numpy() * SH_C0 + 0.5).clip(0, 1) * 255).astype(np.uint8)
        init_sh = int(round((_sp["shN"].shape[1] + 1) ** 0.5)) - 1
        init_name = f"{init_in.value.parent.name}_{init_in.value.stem.removeprefix('splats_')}"
        _pcfg = torch.load(init_in.value.parent / "ckpt.pt", map_location="cpu", mmap=True, weights_only=False)["cfg"] \
            if (init_in.value.parent / "ckpt.pt").exists() else {}
        _meta = dict(masks=_pcfg.get("masks"), mirrors=_pcfg.get("mirrors"))  # the parent run's, by default
        _src = {f"cleaned Gaussians (SH degree {init_sh}) to fine-tune": len(init_xyz)}
    elif init_in.value is None:
        init_xyz = np.array([p.xyz for p in rec.points3D.values()], np.float32)
        init_rgb = np.array([p.color for p in rec.points3D.values()], np.uint8)
        init_name, _src = "colmap", {"COLMAP points": len(init_xyz)}
    else:
        _pc = trimesh.load(init_in.value)
        init_xyz = np.asarray(_pc.vertices, np.float32)
        init_rgb = np.asarray(_pc.colors, np.uint8)[:, :3]
        init_name = init_in.value.stem
        _f = init_in.value.with_suffix(".json")
        _meta = json.loads(_f.read_text()) if _f.exists() else {}
        _src = _meta.get("sources", {"points": len(init_xyz)})
    # Cut-out masks written by notebook 02 (complete folders have a cutouts.json).
    _masks = sorted((p.parent for p in (dataset / "masks").glob("*/cutouts.json")), key=lambda p: p.stat().st_mtime,
                    reverse=True)
    _mopts = {"No masks": None} | {
        f"{p.name} ({len(json.loads((p / 'cutouts.json').read_text())['masked'])} frames)": p.name for p in _masks}
    _want = _meta.get("masks")
    mask_in = mo.ui.dropdown(_mopts, value=next((k for k, v in _mopts.items() if v and v == _want), "No masks"),
                             label="Cut-out masks (pixels left out of the loss)")
    # Mirror masks written by notebook 01 (step 8b): per run, mask those pixels or keep splats out behind the glass.
    _mirrors = sorted((p.parent for p in (dataset / "masks").glob("mirrors_*/mirrors.json")),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    _ropts = {f"{p.name} ({len(json.loads((p / 'mirrors.json').read_text())['planes'])} mirrors)": p.name for p in _mirrors}
    _rwant = _meta.get("mirrors")
    mirror_in = mo.ui.dropdown(_ropts or {"(none)": None},
                               value=next((k for k, v in _ropts.items() if v == _rwant), next(iter(_ropts), "(none)")),
                               label="Mirror planes (notebook 01, step 8b)")
    _modes = {"Off": None, "Mask mirror pixels (no loss there; the mirror stays empty)": "mask",
              "Keep splats out from behind the glass (soft reflection on the surface)": "keepout"}
    _mode = load_settings(scene_dir, "train").get("mirror_mode", "keepout")
    mirror_mode_in = mo.ui.radio(_modes, value=next((k for k, v in _modes.items() if v == _mode), "Off"),
                                 label="Mirrors in training")
    mo.vstack([
        mo.md(f"**{len(init_xyz):,}** starting points: " + ", ".join(f"{k} {n:,}" for k, n in _src.items())),
        mask_in,
        mo.hstack([mirror_in, mirror_mode_in], justify="start", gap=2) if _ropts else mo.md(""),
        mo.md(f"_These points were cut with masks `{_want}`, which aren't written yet: notebook 02, step 5, "
              "**Write masks**._") if _want and _want not in _mopts.values() else mo.md(""),
    ])
    return (
        init_name,
        init_rgb,
        init_sh,
        init_xyz,
        mask_in,
        mirror_in,
        mirror_mode_in,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2 · Settings
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Training settings, restored from the saved settings. Presets are sized for the 12 GB RTX 4070 SUPER.
    """)


@app.cell(hide_code=True)
def _(rec, scene_dir):
    _s = load_settings(scene_dir, "train")
    long_side_in = mo.ui.dropdown(["960", "1280", "1600", "1920"], value=str(_s.get("long_side", 1280)),
                                  label="Training image size (px, long side)")
    test_every_in = mo.ui.slider(0, 20, value=_s.get("test_every", 8), show_value=True,
                                 label="Hold out every N-th image for evaluation (0 = train on all)")
    steps_in = mo.ui.dropdown(["3000", "5000", "7000", "15000", "30000", "50000"], value=str(_s.get("steps", 30000)), label="Steps")
    strategy_in = mo.ui.dropdown(
        {"MCMC (fixed Gaussian budget)": "mcmc", "Default (grow where the gradient is high)": "default"},
        value={"mcmc": "MCMC (fixed Gaussian budget)", "default": "Default (grow where the gradient is high)"}[
            _s.get("strategy", "mcmc")], label="Densification")
    cap_in = mo.ui.slider(0.5, 10.0, step=0.25, value=_s.get("cap_max", 2.0), show_value=True,
                          label="MCMC budget (million Gaussians)")
    sh_in = mo.ui.slider(0, 3, value=_s.get("sh_degree", 3), show_value=True,
                         label="Spherical-harmonics degree (view-dependent colour)")
    aa_in = mo.ui.switch(value=_s.get("antialiased", False), label="Anti-aliased rendering (Mip-Splatting style)")
    pose_in = mo.ui.switch(value=_s.get("pose_opt", False),
                           label="Refine camera poses while training (a learned correction per frame)")# Media = capture folders (one video or one photo group). Leave out a capture whose scene differs (things
    # moved between days): frames that disagree make those places blurry.
    _counts = {}
    for _i in rec.reg_image_ids():
        _c = rec.image(_i).name.rpartition("/")[0]
        _counts[_c] = _counts.get(_c, 0) + 1
    _copts = {f"{_c} ({_n:,} frames)": _c for _c, _n in sorted(_counts.items())}
    _cwant = [k for k, v in _copts.items() if v in (_s.get("captures") or _counts)]
    captures_in = mo.ui.multiselect(_copts, value=_cwant or list(_copts), label="Media used for training (capture folders)")
    return (
        aa_in,
        cap_in,
        captures_in,
        long_side_in,
        pose_in,
        sh_in,
        steps_in,
        strategy_in,
        test_every_in,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Shows the settings with the free GPU memory, picks the starting points at random down to the MCMC budget when there are more (MCMC never removes Gaussians, so a bigger start would stay above the budget all run), works out the scene scale from the cameras, and names the run folder after the settings.
    """)


@app.cell(hide_code=True)
def _(
    aa_in,
    cap_in,
    captures_in,
    dataset,
    init_in,
    init_name,
    init_sh,
    init_xyz,
    long_side_in,
    mask_in,
    mirror_in,
    mirror_mode_in,
    pose_in,
    rec,
    scene_dir,
    sh_in,
    steps_in,
    strategy_in,
    test_every_in,
):
    mo.stop(not captures_in.value, mo.vstack([captures_in, mo.callout(mo.md("Pick at least one capture."), kind="warn")]))
    _all_caps = len(captures_in.value) == len(captures_in.options)
    views = make_views(rec, int(long_side_in.value), test_every_in.value,
                       None if _all_caps else set(captures_in.value))
    _centers = np.array([v.center for v in views])
    # Scene scale as in gsplat: how far the cameras spread around their centre (scales the position learning rate).
    scene_scale = float(np.linalg.norm(_centers - _centers.mean(0), axis=1).max() * 1.1)
    train_cfg = dict(
        init=init_name, long_side=int(long_side_in.value), test_every=test_every_in.value,
        steps=int(steps_in.value), strategy=strategy_in.value, cap_max=cap_in.value,
        sh_degree=sh_in.value if init_sh is None else init_sh,  # a fine-tune keeps its splats' SH degree
        antialiased=aa_in.value, eval_every=1000, scene_scale=round(scene_scale, 4),
        # Starting Gaussians: opacity as in gsplat's presets, size = full nearest-neighbour distance (gsplat's
        # MCMC preset of 0.1× is meant for sparse starts and leaves a dense cloud nearly invisible).
        init_opacity=0.5 if strategy_in.value == "mcmc" else 0.1, init_scale=1.0,
        # Update only the Gaussians visible in each frame (SelectiveAdam, see make_trainer) and gsplat's MCMC penalties.
        visible_adam=True, opacity_reg=0.01, scale_reg=0.01,
    ) | (dict(masks=mask_in.value) if mask_in.value else {}) | (  # only when set, so earlier runs keep their folder
        dict(mirrors=mirror_in.value, mirror_mode=mirror_mode_in.value) if mirror_in.value and mirror_mode_in.value else {}) | (
        # 1e-4: on Home (800 frames, 3000 steps) poses moved ≈ 1 mm / 0.06°, +0.1 dB on training frames; 1e-3 moved
        # them 6–15 mm and lost ≈ 1 dB, so COLMAP's poses were already better than what the photo loss could tell.
        dict(pose_opt=True, pose_opt_lr=1e-4) if pose_in.value else {}) | (
        dict(captures=sorted(captures_in.value)) if not _all_caps else {}) | (  # only a subset, so earlier runs keep their folder
        # fine-tune: start from these cleaned splats (all their parameters), positions at the final learning rate
        dict(finetune=str(init_in.value.relative_to(dataset))) if init_sh is not None else {})
    # MCMC never removes Gaussians (it relocates dead ones and adds only up to the budget), so a start above the
    # budget stays there all run (Home, 8.9 M at 1600 px: 15 GB reserved on a 12 GB card, spilled into shared
    # memory, ≈ 25 s per step). Pick that many starting points at random instead (in the hash: a new run folder).
    if strategy_in.value == "mcmc" and len(init_xyz) > cap_in.value * 1e6 and init_sh is None:
        train_cfg["init_subsample"] = int(cap_in.value * 1e6)
    save_settings(scene_dir, "train", {k: v for k, v in train_cfg.items()
                                       if k not in ("eval_every", "scene_scale", "init", "init_opacity", "init_scale",
                                                    "visible_adam", "opacity_reg", "scale_reg", "masks", "mirrors",
                                                    "mirror_mode", "pose_opt", "pose_opt_lr", "init_subsample", "captures",
                                                    "finetune") and not (k == "sh_degree" and init_sh is not None)}
                  | dict(init=init_in.selected_key, mirror_mode=mirror_mode_in.value, pose_opt=pose_in.value,
                         captures=sorted(captures_in.value)))
    run_dir = dataset / "gsplat" / f"{init_name}_{short_hash(train_cfg)}"
    _free, _total = torch.cuda.mem_get_info()
    _n_test = sum(v.test for v in views)
    _ft = ("" if init_sh is None else
           f"**Fine-tune** of {len(init_xyz):,} cleaned Gaussians: all SH bands from the start (degree {init_sh}, "
           "from the file), positions at a finished run's final learning rate; a few thousand steps are "
           "usually enough. " + ("The MCMC budget is below that count, so no Gaussians are added. "
                                 if strategy_in.value == "mcmc" and len(init_xyz) > cap_in.value * 1e6 else ""))
    _sub = _ft + (f"**{len(init_xyz):,}** starting points > the MCMC budget → **{train_cfg['init_subsample']:,}** picked at "
            "random (MCMC never removes Gaussians). " if "init_subsample" in train_cfg else "")
    mo.vstack([
        mo.md(
            "**Training image size**: larger = sharper but slower (frames are read from disk as needed, a few ahead, so RAM doesn't grow with the frame count). "
            "**MCMC** keeps the number of Gaussians under a fixed budget (predictable GPU memory; ≈ 2 M fits "
            "12 GB comfortably at 1280 px); **Default** is the original 3DGS densification (grows freely). "
            "**Anti-aliasing** helps when frames are taken from very different distances. "
            "**Pose refinement** learns a small shift and turn per training frame from the photo loss (gsplat's "
            "`pose_opt`), for COLMAP poses that are a little off; the corrections are saved with the run. "
            "**Media**: train only on some captures, e.g. one day when things were moved between days (frames "
            "that disagree average into blur). Starting points still come from all captures; Gaussians on things "
            "the chosen frames don't see there fade and get relocated (MCMC), but places only the left-out media "
            "saw keep untrained starting points (cut them out in notebook 02, step 5, if they bother you)."
        ),
        captures_in,
        mo.hstack([long_side_in, steps_in, strategy_in], justify="start", gap=2),
        test_every_in, cap_in, sh_in, aa_in, pose_in,
        mo.md(
            f"{len(views) - _n_test} training / {_n_test} held-out images. {_sub}"
            f"GPU: {_free / 2**30:.1f} of {_total / 2**30:.1f} GB free (other notebooks' kernels hold theirs until "
            f"restarted). Scene scale {scene_scale:.2f}.  \nRun folder: `{run_dir}`"
        ),
    ])
    return run_dir, scene_scale, train_cfg, views


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3 · Train
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Start** / **Stop**. Stop sets a flag the training thread checks every step; it then saves and ends (marimo's own cell Stop can't reach the thread).
    """)


@app.cell(hide_code=True)
def _():
    start_btn = mo.ui.run_button(label="Start / resume training")
    stop_btn = mo.ui.button(label="Stop (saves)", kind="danger",
                            on_click=lambda _: [t.stop.set() for t in TRAINERS.values()])
    mo.hstack([start_btn, stop_btn], justify="start", gap=1)
    return (start_btn,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Picks up this run: from memory if it is already loaded, else from its `ckpt.pt`. **Start** creates the Gaussians (first time; for a fine-tune, reads them from the cleaned file) and launches the training thread; another run's Gaussians are dropped from the GPU first.
    """)


@app.cell(hide_code=True)
def _(
    dataset,
    init_rgb,
    init_xyz,
    run_dir,
    scene_dir,
    scene_scale,
    start_btn,
    train_cfg,
    views,
):
    _busy = [t for t in TRAINERS.values() if t.thread is not None and t.thread.is_alive()]
    _T = TRAINERS.get(run_dir)
    if _T is None and not _busy and (run_dir / "ckpt.pt").exists():
        TRAINERS.clear()
        _T = TRAINERS[run_dir] = load_run(run_dir / "ckpt.pt", views, scene_dir, dataset)

    if start_btn.value and _busy and _busy[0] is not _T:
        _msg = mo.callout(mo.md(f"Another run is training (`{_busy[0].run_dir.name}`) → **Stop** it first."), kind="warn")
    elif start_btn.value and not _busy:
        if _T is None:
            TRAINERS.clear()
            torch.cuda.empty_cache()
            if train_cfg.get("finetune"):  # cleaned splats of an earlier run, all their parameters
                _params = torch.nn.ParameterDict(
                    {k: torch.nn.Parameter(v.float()) for k, v in read_splat_ply(dataset / train_cfg["finetune"]).items()}).cuda()
            else:
                _xyz, _rgb = init_xyz, init_rgb
                if train_cfg.get("init_subsample"):  # random pick down to the MCMC budget (see the settings cell)
                    _keep = np.sort(np.random.default_rng(0).choice(len(init_xyz), train_cfg["init_subsample"], replace=False))
                    _xyz, _rgb = init_xyz[_keep], init_rgb[_keep]
                with mo.status.spinner(title=f"Creating {len(_xyz):,} Gaussians (nearest-neighbour sizes)"):
                    _params = init_splats(_xyz, _rgb, train_cfg["sh_degree"], opacity=train_cfg["init_opacity"],
                                          scale_mult=train_cfg["init_scale"])
            _T = TRAINERS[run_dir] = make_trainer(train_cfg, views, _params, scene_scale, run_dir, scene_dir, dataset)
        if _T.step < train_cfg["steps"]:
            _T.stop.clear()
            _T.error = None
            _T.thread = threading.Thread(target=train, args=(_T,), daemon=True, name=f"gsplat {run_dir.name}")
            _T.thread.start()
        _msg = mo.callout(mo.md(f"Training `{run_dir.name}` in the background → watch it in section 4."), kind="success") \
            if _T.step < train_cfg["steps"] else mo.callout(mo.md("This run is already finished."), kind="info")
    elif _T is not None:
        _msg = mo.callout(mo.md(f"Run `{run_dir.name}`: step {_T.step:,} / {train_cfg['steps']:,} ({_T.phase})."), kind="info")
    else:
        _msg = mo.callout(mo.md("Not trained with these settings yet → press **Start**."), kind="info")
    _msg


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4 · Watch: original vs. current render
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    View controls: which frame to compare, whether to follow the frame the trainer just used, and how often the panel refreshes.
    """)


@app.cell(hide_code=True)
def _(views):
    view_in = mo.ui.slider(0, len(views) - 1, value=next((i for i, v in enumerate(views) if v.test), 0),
                           show_value=True, label="Frame")
    follow_in = mo.ui.switch(value=False, label="Follow training (show the frame just trained on)")
    refresh = mo.ui.refresh(options=["1s", "2s", "5s", "10s", "30s"], default_interval="2s")
    mo.hstack([view_in, follow_in, refresh], justify="start", gap=2)
    return follow_in, refresh, view_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Every refresh: progress, the chosen frame next to the render of the current Gaussians (rendered between two training steps), and the training curves. Held-out frames show how the splats look from views they were not trained on.
    """)


@app.cell(hide_code=True, expand_output=True)
def _(dataset, follow_in, refresh, run_dir, view_in):
    refresh
    T = TRAINERS.get(run_dir)
    mo.stop(T is None, mo.md("_Nothing to show yet: press **Start**._"))

    _i = T.last if follow_in.value and T.last is not None else min(view_in.value, len(T.views) - 1)
    _v = T.views[_i]
    with T.lock, torch.no_grad():
        _img, _ = render(T, _v)
        _render = (_img.clamp(0, 1) * 255).byte().cpu().numpy()
    _orig = read_rgb(dataset / "images" / _v.name, (_v.w, _v.h))
    _psnr = -10 * np.log10(np.mean((_render / 255.0 - _orig / 255.0) ** 2))

    import base64 as _b64  # images inline (a marimo virtual file can be gone before the browser fetches it)
    _s = 720 / max(_v.w, _v.h)  # display size
    _jpg = lambda a: cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(a, None, fx=_s, fy=_s, interpolation=cv2.INTER_AREA),
                                                       cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
    _panel = lambda img, cap: mo.vstack([mo.image("data:image/jpeg;base64," + _b64.b64encode(_jpg(img)).decode()), mo.md(f"<small>{cap}</small>")])

    _h = np.array(T.history) if T.history else np.zeros((0, 5))
    _rate = (_h[-1, 0] - _h[-30, 0]) / (_h[-1, 4] - _h[-30, 4]) if len(_h) > 30 else 0
    _eta = (T.cfg["steps"] - T.step) / _rate / 60 if _rate else 0
    _status = (f"**{T.phase}** · step **{T.step:,}** / {T.cfg['steps']:,}"
               + (f" · {_rate:.1f} steps/s · ≈ {_eta:.0f} min left" if T.phase == "training" and _rate else "")
               + f" · **{len(T.params['means']):,}** Gaussians · {T.seconds / 60:.1f} min trained"
               + (f" · held-out PSNR **{T.evals[-1][1]:.2f} dB**" if T.evals else "")
               + f" · GPU {torch.cuda.memory_reserved() / 2**30:.1f} GB")

    _fig = make_subplots(1, 2, horizontal_spacing=0.08, subplot_titles=("PSNR (dB)", "Gaussians"))
    if len(_h):
        _k = min(50, len(_h))  # moving average over 500 steps
        _sm = np.convolve(_h[:, 2], np.ones(_k) / _k, mode="valid")
        _fig.add_scatter(x=_h[_k - 1:, 0], y=_sm, name="training frames (smoothed)", line=dict(color="#4c78a8"), row=1, col=1)
        _fig.add_scatter(x=_h[:, 0], y=_h[:, 3], name="Gaussians", line=dict(color="#72b7b2"), showlegend=False, row=1, col=2)
    if T.evals:
        _e = np.array(T.evals)
        _fig.add_scatter(x=_e[:, 0], y=_e[:, 1], name="held-out frames", mode="lines+markers",
                         line=dict(color="#e45756"), row=1, col=1)
    _fig.update_xaxes(title_text="step")
    _fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.3))

    mo.vstack([
        mo.md(_status),
        mo.callout(mo.md(f"```\n{T.error}\n```"), kind="danger") if T.error else mo.md(""),
        mo.hstack([
            _panel(_orig, f"original `{_v.name}` ({'held out' if _v.test else 'training'} frame, #{_i})"),
            _panel(_render, f"render at step {T.step:,} · PSNR {_psnr:.2f} dB"),
        ], justify="start", gap=0.5),
        mo.ui.plotly(_fig),
    ])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5 · Look around in 3D
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Switches a browser tab's 3D view between orbiting and first person (look around from where you stand, walk with the keyboard).
    """)


@app.function(hide_code=True)
def set_camera_mode(client, first_person: bool, eye: float) -> None:
    """viser has no first-person mode, but its own camera settings give one: the look-at point sits `eye`
    in front of the camera and the orbit distance is capped there, so dragging turns the view in place.
    viser's keys move: W/S forward/back, A/D sideways, Q/E down/up, arrows turn (the wheel does nothing).
    Orbit: the look-at point moves 20 × `eye` ahead and the cap goes back to viser's default."""
    cam = client.camera
    for _ in range(50):  # a tab that just connected reports its camera a moment later
        try:
            pos, wxyz = cam.position, cam.wxyz
            break
        except AssertionError:
            time.sleep(0.1)
    else:
        return
    ahead = viser.transforms.SO3(np.asarray(wxyz)).as_matrix()[:, 2]  # viser cameras look along +z
    if first_person:
        cam.min_orbit_distance = min(cam.min_orbit_distance, eye / 2)
        cam.look_at = pos + eye * ahead
        cam.max_orbit_distance = eye
    else:
        cam.max_orbit_distance = 1e4
        cam.look_at = pos + 20 * eye * ahead


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Starts this notebook's 3D viewer on port 8082 (01 uses 8080, 02 uses 8081). Runs once per session.
    """)


@app.cell(hide_code=True)
def _():
    import gc as _gc

    # A rerun of this cell must not leave the old server holding the port (viser would move to the next free one).
    for _old in [o for o in _gc.get_objects() if isinstance(o, viser.ViserServer)]:
        _old.stop()
    viewer = viser.ViserServer(host="0.0.0.0", port=8082)
    viewer.scene.set_up_direction("+z")
    # First person or orbit (switch below); a newly opened tab gets the current mode. Look-at 5 cm ahead (metres).
    camera_mode = {"first_person": True, "eye": 0.05}
    viewer.on_client_connect(lambda c: set_camera_mode(c, camera_mode["first_person"], camera_mode["eye"]))
    return camera_mode, viewer


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Viewer controls: send a snapshot of the current Gaussians (viser renders them in the browser; on demand only, since a few million Gaussians are tens of MB per update) and the camera mode.
    """)


@app.cell(hide_code=True)
def _():
    send_btn = mo.ui.run_button(label="Send current Gaussians to the 3D view")
    first_person_in = mo.ui.switch(value=True, label="First-person camera (drag = look around, WASD/QE = move)")
    mo.hstack([send_btn, first_person_in], justify="start", gap=2)
    return first_person_in, send_btn


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Applies the camera mode to every open viewer tab.
    """)


@app.cell(hide_code=True)
def _(camera_mode, first_person_in, viewer):
    camera_mode["first_person"] = first_person_in.value
    for _c in viewer.get_clients().values():
        set_camera_mode(_c, camera_mode["first_person"], camera_mode["eye"])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Draws the snapshot in the viewer.
    """)


@app.cell(hide_code=True)
def _(run_dir, send_btn, viewer):
    _T = TRAINERS.get(run_dir)
    if send_btn.value and _T is not None:
        with _T.lock, torch.no_grad():
            _p = _T.params
            _q = F.normalize(_p["quats"], dim=-1)
            _w, _x, _y, _z = _q.unbind(-1)
            _rot = torch.stack([
                1 - 2 * (_y * _y + _z * _z), 2 * (_x * _y - _w * _z), 2 * (_x * _z + _w * _y),
                2 * (_x * _y + _w * _z), 1 - 2 * (_x * _x + _z * _z), 2 * (_y * _z - _w * _x),
                2 * (_x * _z - _w * _y), 2 * (_y * _z + _w * _x), 1 - 2 * (_x * _x + _y * _y),
            ], -1).view(-1, 3, 3)
            _rs = _rot * torch.exp(_p["scales"])[:, None, :]
            _cov = (_rs @ _rs.transpose(1, 2)).cpu().numpy()
            _means = _p["means"].cpu().numpy()
            _rgb = (_p["sh0"][:, 0] * SH_C0 + 0.5).clamp(0, 1).cpu().numpy()
            _opa = torch.sigmoid(_p["opacities"])[:, None].cpu().numpy()
        viewer.scene.add_gaussian_splats("/splats", centers=_means, covariances=_cov, rgbs=_rgb, opacities=_opa)
    _port = viewer.get_port()
    mo.vstack([
        mo.Html(f'<iframe src="http://localhost:{_port}" style="width:100%;height:680px;border:0;border-radius:8px"></iframe>'),
        mo.md(f"Full screen: <http://localhost:{_port}>. Colours shown without the view-dependent part (SH degree 0). "
              "First person: drag to look around, W/S forward/back, A/D sideways, Q/E down/up."),
    ])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6 · Clean up floaters (chat §19)
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Controls for measuring: how many neighbours, and the **Measure isolation** button.
    """)


@app.cell(hide_code=True)
def _(scene_dir):
    _s = load_settings(scene_dir, "splat_cleanup")
    clean_k_in = mo.ui.dropdown(["10", "20", "30"], value=str(_s.get("k", 20)), label="Neighbours (k)")
    measure_btn = mo.ui.run_button(label="Measure isolation")
    mo.vstack([
        mo.md(
            "Floaters are Gaussians hanging in mid-air away from any surface; from the training views they hide in "
            "front of or behind things, from new viewpoints they show up as blotches. Chat §19's filter for a trained "
            "splat: remove a Gaussian when its mean distance to its k nearest neighbours is far above the average "
            "(isolated), or when it is nearly transparent.  \n"
            "Works on this run's **last saved checkpoint** (`ckpt.pt`, written every 5,000 steps and on Stop), not on "
            "the live Gaussians, so training is never touched. Measuring 5 M Gaussians takes a minute or two on the "
            "CPU and ≈ 2 GB of RAM; the result is cached next to the checkpoint."
        ),
        mo.hstack([clean_k_in, measure_btn], justify="start", gap=1),
    ])
    return clean_k_in, measure_btn


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Measures isolation for the checkpoint when the button is pressed and caches it (`isolation_k<k>.npz`, tied to the checkpoint's time stamp); otherwise loads the cache.
    """)


@app.cell(hide_code=True)
def _(clean_k_in, measure_btn, run_dir, scene_dir):
    _ck = run_dir / "ckpt.pt"
    mo.stop(not _ck.exists(), mo.callout(mo.md(
        "No checkpoint for this run yet (the first one is saved at step 5,000, or on **Stop**)."), kind="info"))
    _cache = run_dir / f"isolation_k{clean_k_in.value}.npz"
    _mtime = _ck.stat().st_mtime
    _fresh = _cache.exists() and float(np.load(_cache)["ckpt_mtime"]) == _mtime

    if measure_btn.value and not _fresh:
        _t0 = time.time()
        with mo.status.spinner(title="Reading the checkpoint"):
            _p, _step = load_splat_params(_ck)
        _xyz = _p["means"].numpy()
        np.savez(_cache, md=isolation_scores(_xyz, int(clean_k_in.value)), means=_xyz.astype(np.float32),
                 opacity=torch.sigmoid(_p["opacities"]).numpy().astype(np.float32), step=_step, ckpt_mtime=_mtime)
        del _p, _xyz
        log_step(scene_dir, "splat_isolation", dict(run_dir=str(run_dir), k=int(clean_k_in.value)),
                 dict(cache=str(_cache), step=_step, seconds=round(time.time() - _t0, 1)))
        _fresh = True

    mo.stop(not _fresh, mo.callout(mo.md(
        "Not measured for the current checkpoint yet → press **Measure isolation**."
        + (" (The checkpoint changed since the last measurement.)" if _cache.exists() else "")), kind="info"))
    clean_src = dict(np.load(_cache))
    mo.callout(mo.md(f"Measured {len(clean_src['md']):,} Gaussians from the step-{int(clean_src['step']):,} checkpoint."), kind="success")
    return (clean_src,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Thresholds for the two filters (they apply instantly to the measured values), the 3D preview switch and the **Write cleaned splats** button.
    """)


@app.cell(hide_code=True)
def _(scene_dir):
    _s = load_settings(scene_dir, "splat_cleanup")
    iso_in = mo.ui.slider(0.5, 5.0, step=0.25, value=_s.get("std_ratio", 2.0), show_value=True,
                          label="Isolated if mean neighbour distance > average + N × std")
    min_opa_in = mo.ui.slider(0.0, 0.3, step=0.01, value=_s.get("min_opacity", 0.05), show_value=True,
                              label="Nearly transparent if opacity <")
    show_removed_in = mo.ui.switch(value=True, label="Show the removed Gaussians in the 3D view (red)")
    clean_write_btn = mo.ui.run_button(label="Write cleaned splats")
    return clean_write_btn, iso_in, min_opa_in, show_removed_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Applies the thresholds: counts per filter, the distribution of neighbour distances with the cut-off, and the removed Gaussians drawn in red in the 3D view above.
    """)


@app.cell(hide_code=True)
def _(
    clean_k_in,
    clean_src,
    clean_write_btn,
    iso_in,
    min_opa_in,
    show_removed_in,
    viewer,
):
    _md, _opa = clean_src["md"], clean_src["opacity"]
    _cut = float(_md.mean() + iso_in.value * _md.std())
    _iso, _faint = _md > _cut, _opa < min_opa_in.value
    clean_keep = ~(_iso | _faint)

    # Histogram of neighbour distances on a log axis (computed here; 5 M raw values are too many for the browser).
    _edges = np.logspace(np.log10(max(float(_md.min()), 1e-6)), np.log10(float(_md.max()) + 1e-9), 120)
    _cnt, _ = np.histogram(_md, _edges)
    _fig = go.Figure(go.Bar(x=np.sqrt(_edges[:-1] * _edges[1:]) * 1000, y=_cnt, marker_color="#4c78a8",
                            hovertemplate="%{x:.1f} mm<br>%{y:,} Gaussians<extra></extra>"))
    _fig.add_vline(x=_cut * 1000, line=dict(color="#e45756", dash="dash"))
    _fig.update_xaxes(type="log", title_text=f"mean distance to {clean_k_in.value} nearest neighbours (mm)")
    _fig.update_yaxes(type="log", title_text="Gaussians")
    _fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10))

    # Removed ones in red (at most 300k drawn, so the browser stays responsive).
    _gone = np.flatnonzero(~clean_keep)
    _show = _gone if len(_gone) <= 300_000 else np.random.default_rng(0).choice(_gone, 300_000, replace=False)
    _h = viewer.scene.add_point_cloud("/cleanup/removed", clean_src["means"][_show], colors=(230, 40, 40), point_size=0.005)
    _h.visible = show_removed_in.value

    _n = len(_md)
    mo.vstack([
        mo.hstack([iso_in, min_opa_in], justify="start", gap=2),
        mo.ui.plotly(_fig),
        mo.md(
            f"Isolated (> {_cut * 1000:.1f} mm): **{_iso.sum():,}** · nearly transparent: **{_faint.sum():,}** · "
            f"removed in total **{(~clean_keep).sum():,}** of {_n:,} ({(~clean_keep).mean():.1%}); keeping {clean_keep.sum():,}."
            + (f" The 3D view shows a random 300,000 of them." if len(_gone) > 300_000 else "")
        ),
        mo.hstack([show_removed_in, clean_write_btn], justify="start", gap=2),
    ])
    return (clean_keep,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Writes the kept Gaussians to `splats_clean_<hash>.ply` next to `splats.ply` (hash of the thresholds and checkpoint step), re-reading the parameters from the same checkpoint.
    """)


@app.cell(hide_code=True)
def _(
    clean_k_in,
    clean_keep,
    clean_src,
    clean_write_btn,
    iso_in,
    min_opa_in,
    run_dir,
    scene_dir,
):
    clean_cfg = dict(k=int(clean_k_in.value), std_ratio=iso_in.value, min_opacity=min_opa_in.value,
                     step=int(clean_src["step"]))
    clean_path = run_dir / f"splats_clean_{short_hash(clean_cfg)}.ply"
    if clean_write_btn.value and not clean_path.exists():
        mo.stop(float(clean_src["ckpt_mtime"]) != (run_dir / "ckpt.pt").stat().st_mtime, mo.callout(mo.md(
            "The checkpoint was saved again since measuring → press **Measure isolation** again."), kind="warn"))
        save_settings(scene_dir, "splat_cleanup", {k: v for k, v in clean_cfg.items() if k != "step"})
        with mo.status.spinner(title="Writing cleaned splats"):
            _p, _ = load_splat_params(run_dir / "ckpt.pt")
            _keep = torch.from_numpy(clean_keep)
            export_splats(*(_p[k][_keep] for k in ("means", "scales", "quats", "opacities", "sh0", "shN")),
                          format="ply", save_to=str(clean_path))
            del _p
        log_step(scene_dir, "splat_cleanup", clean_cfg | dict(run_dir=str(run_dir)), dict(
            path=str(clean_path), kept=int(clean_keep.sum()), removed=int((~clean_keep).sum())))
    mo.callout(mo.md(
        f"Cleaned splats → `{clean_path}` ({int(clean_keep.sum()):,} Gaussians)." if clean_path.exists() else
        f"Not written with these thresholds yet → press **Write cleaned splats** (→ `{clean_path.name}`)."
    ), kind="success" if clean_path.exists() else "info")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7 · Export for viewers (orientation)
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Refresh button for the list of splat files below (e.g. after writing a cleaned file in section 6).
    """)


@app.cell(hide_code=True)
def _():
    ply_refresh_btn = mo.ui.button(label="↻ Refresh file list")
    return (ply_refresh_btn,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Controls for the export: which splat file, which viewer convention, a turn about the up axis, centring, and the **Export** button.
    """)


@app.cell(hide_code=True)
def _(ply_refresh_btn, run_dir, scene_dir):
    ply_refresh_btn
    _s = load_settings(scene_dir, "viewer_export")
    _plys = sorted(run_dir.glob("splats*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    mo.stop(not _plys, mo.callout(mo.md("No `splats*.ply` in this run yet (written at every checkpoint and when training ends)."), kind="info"))
    export_src_in = mo.ui.dropdown({p.name: p for p in _plys}, value=_plys[0].name, label="Splat file (newest first)")
    _presets = {
        "−Y up · 3DGS / COLMAP standard (SuperSplat, PlayCanvas, Unity plugin, most web viewers)": "-y",
        "+Z up · Blender, Unreal (as trained)": "+z",
        "+Y up · plain three.js / glTF scenes": "+y",
    }
    export_preset_in = mo.ui.dropdown(_presets, value=next((k for k, v in _presets.items() if v == _s.get("preset", "-y")),
                                                          next(iter(_presets))), label="Viewer convention")
    export_yaw_in = mo.ui.slider(-180, 180, step=15, value=_s.get("yaw", 0), show_value=True,
                                 label="Turn about the up axis (°)")
    export_centre_in = mo.ui.switch(value=_s.get("centre", True), label="Put the origin in the middle of the camera path")
    export_btn = mo.ui.run_button(label="Export")
    mo.vstack([
        mo.md(
            "PLY has no fixed axis convention. Trained splats are **+Z up** in metres (aligned in notebook 01). Most 3DGS "
            "viewers expect the **COLMAP convention, +Y pointing into the floor**, and flip it themselves; Blender and "
            "Unreal are +Z up. The export rotates positions, splat orientations and the view-dependent colour, so "
            "nothing changes but the axes. Viewers orbit around the origin, so centring helps.  \n"
            "5 M Gaussians are a ≈ 1.2 GB file and need ≈ 5 GB of RAM while writing."
        ),
        mo.hstack([export_src_in, ply_refresh_btn], justify="start", gap=1),
        export_preset_in,
        mo.hstack([export_yaw_in, export_centre_in], justify="start", gap=2),
        export_btn,
    ])
    return (
        export_btn,
        export_centre_in,
        export_preset_in,
        export_src_in,
        export_yaw_in,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Writes `export/<file>_<convention>_<hash>.ply` in the run folder when **Export** is pressed and shows where to find it from Windows.
    """)


@app.cell(hide_code=True)
def _(
    export_btn,
    export_centre_in,
    export_preset_in,
    export_src_in,
    export_yaw_in,
    run_dir,
    scene_dir,
    views,
):
    export_cfg = dict(source=export_src_in.value.name, preset=export_preset_in.value, yaw=export_yaw_in.value,
                      centre=export_centre_in.value)
    _tag = {"-y": "ydown", "+z": "zup", "+y": "yup"}[export_cfg["preset"]] + (f"_yaw{export_cfg['yaw']}" if export_cfg["yaw"] else "")
    export_path = run_dir / "export" / f"{export_src_in.value.stem}_{_tag}_{short_hash(export_cfg)}.ply"

    if export_btn.value and not export_path.exists():
        save_settings(scene_dir, "viewer_export", {k: v for k, v in export_cfg.items() if k != "source"})
        _t0 = time.time()
        _R = orientation_matrix(export_cfg["preset"], export_cfg["yaw"])
        _centre = np.mean([v.center for v in views], axis=0) if export_cfg["centre"] else np.zeros(3)
        with mo.status.spinner(title=f"Reading {export_src_in.value.name}"):
            _p = read_splat_ply(export_src_in.value)
        with mo.status.spinner(title=f"Rotating {len(_p['means']):,} Gaussians (incl. view-dependent colour) and writing"):
            _p = rotate_splats(_p, _R, -_R @ _centre)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            export_splats(*(_p[k] for k in ("means", "scales", "quats", "opacities", "sh0", "shN")),
                          format="ply", save_to=str(export_path))
            del _p
        log_step(scene_dir, "viewer_export", export_cfg | dict(run_dir=str(run_dir)), dict(
            path=str(export_path), rotation=np.round(_R, 6).tolist(), seconds=round(time.time() - _t0, 1)))

    _win = "\\\\wsl.localhost\\" + os.environ.get("WSL_DISTRO_NAME", "Ubuntu") + str(export_path).replace("/", "\\")
    mo.callout(mo.md(
        f"Exported → `{export_path}`  \nFrom Windows (drag into SuperSplat etc.): `{_win}`" if export_path.exists() else
        f"Not exported with these settings yet → press **Export** (→ `{export_path.name}`)."
    ), kind="success" if export_path.exists() else "info")


if __name__ == "__main__":
    app.run()
