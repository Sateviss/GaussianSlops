"""Undistort and Train Splats (BLENDER_PLAN.md §7 Rasters & masks, Splats).

Ref: notebooks/01_video_to_sparse.py (undistort cell), notebooks/03_train_gsplat.py (`make_views`, `ssim`,
`init_splats`, `make_trainer`, `render`, `evaluate`, `save_run`, `train`, `load_frame`).
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..images import read_image
from ..runtime import Job, JobError, node
from .sfm import export_model, keep_selected_frames, link_or_copy, points_keep

SH_C0 = 0.28209479177387814


# ---- Undistort -----------------------------------------------------------------------------------

def frame_files(h: dict) -> dict[str, Path]:
    """Model image name (`<capture id>/<file>`) → frame file, for every frame of a Frames handle."""
    root = Path(h.get("bake_dir") or "")
    return {f"{c['id']}/{n}": root / c["dir"] / n for c in h.get("captures", []) for n in c.get("names", [])}


def _image_root(job: Job, frames: dict, files: dict[str, Path]) -> tuple[Path, bool]:
    """One folder holding `<capture id>/<file>` for every frame, as COLMAP reads them: the frames' own common root
    when their folders are laid out that way (Pick Frames, Features' images), else a copy into the bake (exFAT has no
    folder links). Returns (root, made a copy)."""
    roots = set()
    for name, p in files.items():
        cap = tuple(name.split("/")[:-1])
        parts = p.parent.parts
        roots.add(Path(*parts[: -len(cap)]) if cap and tuple(parts[-len(cap):]) == cap else None)
    if len(roots) == 1 and None not in roots:
        return roots.pop(), False
    tmp = job.out_dir / "input"
    job.progress.set(message="copying the frames (no folder links on this drive)")
    root = Path(frames.get("bake_dir") or "")
    for c in frames.get("captures", []):
        link_or_copy(root / c["dir"], tmp / c["id"], list(c.get("names", [])))
    return tmp, True


@node("undistort")
def undistort(job: Job) -> dict:
    """COLMAP's image undistorter (pycolmap `undistort_images`): the linked frames resampled to pinhole cameras
    without distortion → Views: the frames plus the model with those cameras (`sparse/*.bin`, the layout COLMAP's
    MVS reads). The
    model's cameras are rescaled to the linked frames' size first (Resize Frames upstream), and each model frame is
    matched to its linked frame by capture and file name without extension. Model frames with no linked frame,
    and frames not kept by Filter Cameras, are left out."""
    import cv2
    import pycolmap

    cams, frames = job.input("cameras"), job.input("frames")
    rec = pycolmap.Reconstruction(str(Path(cams["bake_dir"]) / cams["model"]))
    gone = keep_selected_frames(rec, cams)
    files = frame_files(frames)
    by_stem = {name.rsplit(".", 1)[0]: name for name in files}
    missing, sized = [], set()
    for iid in list(rec.reg_image_ids()):
        im = rec.image(iid)
        name = by_stem.get(im.name.rsplit(".", 1)[0])
        if name is None:
            missing.append(im.name)
            rec.deregister_frame(im.frame_id)
            continue
        im.name = name  # the linked frame's file (Resize Frames may change the extension)
        if im.camera_id not in sized:  # one camera per capture: its size from its first frame
            sized.add(im.camera_id)
            img = cv2.imread(str(files[name]), cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
            if img is None:
                raise JobError(f"can't read {files[name]}")
            cam = rec.camera(im.camera_id)
            if (cam.width, cam.height) != (img.shape[1], img.shape[0]):
                cam.rescale(int(img.shape[1]), int(img.shape[0]))
    n = rec.num_reg_images()
    if n == 0:
        raise JobError("no model frame has a linked frame: link the Frames the model was made from")
    src = job.out_dir / "model_in"
    src.mkdir(parents=True, exist_ok=True)
    rec.write(str(src))
    images, copied = _image_root(job, frames, {rec.image(i).name: files[rec.image(i).name]
                                               for i in rec.reg_image_ids()})
    job.progress.set(message=f"undistorting {n:,} frames", fraction=0.02)
    job.progress.watch_dirs.append(job.out_dir / "images")
    done = threading.Event()

    def count():  # pycolmap reports only to the log: count the written frames
        while not done.wait(1.0):
            k = sum(1 for p in (job.out_dir / "images").rglob("*") if p.is_file())
            job.progress.set(fraction=0.02 + 0.9 * min(k / max(n, 1), 1.0), message=f"undistorted {k:,} of {n:,} frames")

    threading.Thread(target=count, daemon=True).start()
    try:
        pycolmap.undistort_images(str(job.out_dir), str(src), str(images), output_type="COLMAP",
                                  num_threads=int(job.perf.get("threads", 0) or 0) or -1)
    finally:
        done.set()
    shutil.rmtree(src, ignore_errors=True)
    if copied:
        shutil.rmtree(images, ignore_errors=True)
    for f in ("run-colmap-geometric.sh", "run-colmap-photometric.sh"):
        (job.out_dir / f).unlink(missing_ok=True)
    out = pycolmap.Reconstruction(str(job.out_dir / "sparse"))
    job.progress.set(message="exporting the cameras", fraction=0.95)
    export_model(out, job.out_dir)
    (job.out_dir / "points.npz").unlink(missing_ok=True)  # the points are the input's: Train reads those

    # Frames handle of the undistorted frames: per capture, the frames the model kept, in the linked order.
    kept = {out.image(i).name: out.camera(out.image(i).camera_id) for i in out.reg_image_ids()}
    out_caps, info = [], {}
    for c in frames.get("captures", []):
        names = [nm for nm in c.get("names", []) if f"{c['id']}/{nm}" in kept]
        if not names:
            continue
        cam = kept[f"{c['id']}/{names[0]}"]
        cap = {k: v for k, v in c.items() if k not in ("dir", "names", "indices", "times", "width", "height")}
        pos = {nm: k for k, nm in enumerate(c.get("names", []))}
        for key in ("indices", "times"):
            if len(c.get(key) or []) == len(c.get("names", [])):
                cap[key] = [c[key][pos[nm]] for nm in names]
        out_caps.append({**cap, "dir": f"images/{c['id']}", "names": names, "width": cam.width, "height": cam.height})
        info[c["id"]] = f"{len(names):,} frames · {cam.width}×{cam.height}"
    if gone:
        info["_selected"] = f"{len(gone):,} frames not selected"
    if missing:
        info["_missing"] = f"⚠ {len(missing):,} model frames have no linked frame"
    views = dict(type="views", space={"kind": "undistorted"}, captures=out_caps, file="cameras.npz", model="sparse",
                 n=out.num_reg_images(), coords=cams.get("coords"))
    outputs = {"views": views}
    return dict(outputs=outputs, info=info)


# ---- Train Splats --------------------------------------------------------------------------------

def load_array(h: dict) -> np.ndarray:
    """An Array input's values, all groups in order (the add-on writes in-memory Arrays into the job folder)."""
    root = Path(h.get("bake_dir") or "")
    out = []
    for g in h.get("groups", []):
        with np.load(root / g["file"]) as z:
            out.append(z[g.get("key", "values")])
    return np.concatenate(out) if out else np.zeros(0)


def held_out_names(vh: dict, sel: dict | None) -> set[str]:
    """Frame names a Held Out Selection (an Array on the Views' frames, in their cameras.npz order) marks true."""
    if not sel:
        return set()
    with np.load(Path(vh["bake_dir"]) / vh["file"]) as z:
        names = [str(n) for n in z["names"]]
    a = load_array(sel).astype(bool)
    if len(a) != len(names):
        raise JobError(f"Held Out has {len(a)} values for {len(names)} frames: make it from these Views")
    return {n for n, t in zip(names, a) if t}


def make_views(rec, held_out: set[str], names=None) -> list:
    """One entry per registered frame (sorted by name; only `names` if given): size, K, the world → camera matrix,
    held out when its name is in `held_out` (notebook 03 `make_views`; frames are trained at their own size: Resize
    Frames before Undistort makes them smaller)."""
    views = []
    ids = sorted((i for i in rec.reg_image_ids() if names is None or rec.image(i).name in names),
                 key=lambda i: rec.image(i).name)
    for k, i in enumerate(ids):
        im = rec.image(i)
        cam = rec.camera(im.camera_id)
        w, h = cam.width, cam.height
        K = cam.calibration_matrix().astype(np.float32)
        cfw = im.cam_from_world
        viewmat = np.eye(4, dtype=np.float32)
        viewmat[:3] = (cfw() if callable(cfw) else cfw).matrix()
        views.append(SimpleNamespace(name=im.name, idx=k, w=w, h=h, K=K, viewmat=viewmat,
                                     center=np.asarray(im.projection_center()),
                                     test=im.name in held_out))
    return views


def read_rgb(path: Path, size: tuple[int, int]) -> np.ndarray:
    import cv2

    img = read_image(path)
    if img is None:
        raise JobError(f"can't read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if (img.shape[1], img.shape[0]) != tuple(size):
        img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
    return img


def ssim(x, y, size: int = 11, sigma: float = 1.5):
    """Mean SSIM of two [1, C, H, W] images in 0..1 (Gaussian 11×11 window)."""
    import torch
    import torch.nn.functional as F

    g = torch.exp(-((torch.arange(size, device=x.device) - size // 2) ** 2) / (2 * sigma**2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :]).expand(x.shape[1], 1, size, size).contiguous()
    blur = lambda t: F.conv2d(t, win, padding=size // 2, groups=x.shape[1])
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))).mean()


def init_splats(xyz: np.ndarray, rgb: np.ndarray, sh_degree: int, opacity: float, scale_mult: float):
    """Gaussians at the points: size = RMS distance to the 3 nearest neighbours × `scale_mult`, the point's colour,
    random rotation, one opacity (notebook 03 `init_splats`)."""
    import torch
    import torch.nn.functional as F
    from scipy.spatial import cKDTree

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


def render(p, v, sh_degree: int, antialiased: bool):
    import torch
    from gsplat import rasterization

    K = torch.as_tensor(v.K, device="cuda")[None]
    viewmat = torch.as_tensor(v.viewmat, device="cuda")[None]
    img, _, info = rasterization(
        p["means"], p["quats"], torch.exp(p["scales"]), torch.sigmoid(p["opacities"]),
        torch.cat([p["sh0"], p["shN"]], 1), viewmat, K, v.w, v.h, sh_degree=sh_degree, packed=False,
        rasterize_mode="antialiased" if antialiased else "classic")
    return img[0], info


def _init_points(job: Job) -> tuple[np.ndarray, np.ndarray]:
    pts = job.input("points")
    with np.load(Path(pts["bake_dir"]) / pts["file"]) as z:
        xyz, rgb = z["xyz"].astype(np.float32), z["rgb"].astype(np.float32)
    keep = points_keep(pts)
    if keep is not None:
        xyz, rgb = xyz[keep], rgb[keep]
    if len(xyz) < 4:
        raise JobError("the starting Points have fewer than 4 points")
    return xyz, rgb


def splats_params(job: Job, sh_degree: int):
    """Continue training (notebook 03 fine-tune): every Gaussian parameter from the linked Splats (Filter Splats'
    kept ones only), SH bands padded with zeros up to `sh_degree` (never fewer than the file has). Returns
    (params, SH degree used)."""
    import torch

    from .environment import read_splats

    sh_in = job.input("splats")
    z = read_splats(Path(sh_in["bake_dir"]) / (sh_in.get("ply") or sh_in["file"]))
    keep = points_keep(sh_in)  # Filter Splats' mask has Filter Points' format
    if keep is not None:
        z = {k: v[keep] for k, v in z.items()}
    if len(z["means"]) < 4:
        raise JobError("the starting Splats have fewer than 4 Gaussians")
    file_deg = int(round(np.sqrt(z["sh"].shape[1]))) - 1
    deg = max(file_deg, sh_degree)
    sh = np.zeros((len(z["sh"]), (deg + 1) ** 2, 3), np.float32)
    sh[:, :z["sh"].shape[1]] = z["sh"]
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
    q = z["quats"] / np.maximum(np.linalg.norm(z["quats"], axis=1, keepdims=True), 1e-12)
    return torch.nn.ParameterDict({
        "means": t(z["means"]), "scales": t(z["scales"]), "quats": t(q), "opacities": t(z["opacities"]),
        "sh0": t(sh[:, :1]), "shN": t(sh[:, 1:]),
    }).cuda(), deg


def _save_preview(path: Path, img, gt) -> None:
    """Render | photo side by side (JPEG)."""
    import cv2

    a = (img.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    b = (gt.cpu().numpy() * 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([a, b], 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def write_live(path: Path, p) -> None:
    """A Viewer snapshot while training: the splats with SH degree 0 only (a quarter of the full file), written whole
    then renamed, so a reader never sees half a file."""
    import torch
    from gsplat import export_splats

    with torch.no_grad():
        tmp = path.with_name(path.stem + ".tmp.ply")
        export_splats(p["means"], p["scales"], p["quats"], p["opacities"], p["sh0"], p["shN"][:, :0],
                      format="ply", save_to=str(tmp))
    os.replace(tmp, path)


@node("train_splats")
def train_splats(job: Job) -> dict:
    """gsplat training (notebook 03 `train`): MCMC strategy, SelectiveAdam (only Gaussians visible in the frame
    step: a walk-through otherwise fades to haze), loss 0.8·L1 + 0.2·(1 − SSIM) + MCMC's opacity/scale
    regularisers, one more SH band every 1000 steps, frames streamed from disk 8 ahead in 4 threads."""
    import pycolmap
    import torch
    from gsplat import export_splats
    from gsplat.optimizers import SelectiveAdam
    from gsplat.strategy import MCMCStrategy

    if not torch.cuda.is_available():
        raise JobError("no CUDA GPU visible to the worker's torch")
    s = job.settings
    steps, sh_degree = int(s.get("steps", 7000)), int(s.get("sh_degree", 3))
    antialiased = bool(s.get("antialiased", False))
    vh = job.input("views")
    if (vh.get("space") or {}).get("kind") != "undistorted":
        raise JobError("gsplat needs pinhole frames: link Undistort's Views")
    rec = pycolmap.Reconstruction(str(Path(vh["bake_dir"]) / vh["model"]))
    files = frame_files(vh)
    views = make_views(rec, held_out_names(vh, job.input("held_out", required=False)), set(files))
    if not views:
        raise JobError("the Views have no frames")
    centres = np.array([v.center for v in views])
    # gsplat's scene scale (radius of the camera spread × 1.1), from the 99th percentile: the global mapper puts
    # a few frames far away.
    scene_scale = float(np.percentile(np.linalg.norm(centres - np.median(centres, 0), axis=1), 99) * 1.1) or 1.0
    torch.manual_seed(0)
    np.random.seed(0)

    finetune = job.input("splats", required=False) is not None
    if finetune:
        # Continuing from Splats: fresh optimiser, every SH band from the first step, positions at the final 1 %
        # learning rate of a fresh run (no decay), so trained detail isn't shaken loose.
        job.progress.set(message="starting from the linked splats", fraction=0.0)
        params, sh_degree = splats_params(job, sh_degree)
        start = f"from {len(params['means']):,} Gaussians"
    else:
        job.progress.set(message="starting Gaussians from the points", fraction=0.0)
        xyz, rgb = _init_points(job)
        params = init_splats(xyz, rgb, sh_degree, float(s.get("init_opacity", 0.5)), float(s.get("init_scale", 1.0)))
        start = f"from {len(xyz):,} points"
    n_start = len(params["means"])
    lrs = dict(means=1.6e-4 * scene_scale * (0.01 if finetune else 1.0), scales=5e-3, quats=1e-3, opacities=5e-2,
               sh0=2.5e-3, shN=2.5e-3 / 20)
    optimizers = {k: SelectiveAdam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15, betas=(0.9, 0.999))
                  for k, lr in lrs.items()}
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"],
                                                       gamma=1.0 if finetune else 0.01 ** (1 / steps))
    cap = max(int(float(s.get("max_gaussians", 1.0)) * 1e6), n_start)
    strategy = MCMCStrategy(cap_max=cap, refine_stop_iter=int(steps * 25 / 30))
    state = strategy.initialize_state()
    strategy.check_sanity(params, optimizers)

    test = [i for i, v in enumerate(views) if v.test]
    train_ids = [i for i, v in enumerate(views) if not v.test] or list(range(len(views)))
    eval_ids = test[:: max(1, len(test) // 30)]

    def load(i):
        v = views[i]
        return read_rgb(files[v.name], (v.w, v.h))

    @torch.no_grad()
    def evaluate(sh_now: int, preview: Path | None = None):
        psnrs = []
        for k, i in enumerate(eval_ids):
            img, _ = render(params, views[i], sh_now, antialiased)
            gt = torch.from_numpy(load(i)).cuda().float() / 255
            psnrs.append(float(-10 * torch.log10(((img.clamp(0, 1) - gt) ** 2).mean())))
            if preview is not None and k == 0:
                _save_preview(preview, img, gt)
        return float(np.mean(psnrs)) if psnrs else None

    history, evals, order, ahead = [], [], [], []
    pool = ThreadPoolExecutor(int(job.perf.get("loader_threads", 4) or 4))
    eval_every = max(500, steps // 10)
    live_every = int(job.perf.get("update_every", 0) or 0)  # Viewer snapshots while training (0 = none)
    live = job.out_dir / "live_splats.ply"
    t0, psnr_train, sh_now = time.time(), 0.0, 0
    for step in range(steps):
        while len(ahead) < 8:
            if not order:
                order = list(np.random.permutation(train_ids))
            j = order.pop()
            ahead.append((j, pool.submit(load, j)))
        i, fut = ahead.pop(0)
        gt = torch.from_numpy(fut.result()).cuda(non_blocking=True).float() / 255
        sh_now = sh_degree if finetune else min(step // 1000, sh_degree)
        img, info = render(params, views[i], sh_now, antialiased)
        l1 = (img - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        loss = loss + 0.01 * torch.sigmoid(params["opacities"]).mean() + 0.01 * torch.exp(params["scales"]).mean()
        loss.backward()
        visible = (info["radii"] > 0).all(-1).any(0)
        for opt in optimizers.values():
            opt.step(visible)
            opt.zero_grad(set_to_none=True)
        scheduler.step()
        strategy.step_post_backward(params, optimizers, state, step, info, lr=scheduler.get_last_lr()[0])
        if (step + 1) % 10 == 0:
            mse = float(((img.detach().clamp(0, 1) - gt) ** 2).mean())
            psnr_train = 0.9 * psnr_train + 0.1 * (-10 * np.log10(max(mse, 1e-10))) if psnr_train else -10 * np.log10(max(mse, 1e-10))
            history.append((step + 1, float(loss.item()), psnr_train, len(params["means"]), time.time() - t0))
            msg = f"step {step + 1:,}/{steps:,} · {len(params['means']):,} Gaussians · train {psnr_train:.1f} dB"
            if evals:
                msg += f" · held-out {evals[-1][1]:.1f} dB"
            job.progress.set(fraction=(step + 1) / steps, message=msg)
        if live_every and (step + 1) % live_every == 0 and step + 1 < steps:
            write_live(live, params)
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            psnr = evaluate(sh_now, job.out_dir / "preview.jpg")
            if psnr is not None:
                evals.append((step + 1, psnr))
    pool.shutdown(cancel_futures=True)
    seconds = time.time() - t0

    job.progress.set(message="saving", fraction=1.0)
    p = {k: v.detach() for k, v in params.items()}
    export_splats(p["means"], p["scales"], p["quats"], p["opacities"], p["sh0"], p["shN"],
                  format="ply", save_to=str(job.out_dir / "splats.ply"))
    live.unlink(missing_ok=True)
    torch.save(dict(step=steps, params=p, settings=s, scene_scale=scene_scale), job.out_dir / "ckpt.pt")
    metrics = dict(steps=steps, gaussians=len(p["means"]), minutes=round(seconds / 60, 1), scene_scale=scene_scale,
                   test_psnr=evals[-1][1] if evals else None, history=history, evals=evals)
    (job.out_dir / "metrics.json").write_text(json.dumps(metrics))
    info = {"Gaussians": f"{len(p['means']):,} ({start})",
            "frames": f"{len(train_ids):,} trained, {len(test):,} held out",
            "PSNR": (f"held-out {evals[-1][1]:.2f} dB · " if evals else "") + f"train {psnr_train:.2f} dB",
            "time": f"{seconds / 60:.1f} min ({steps / max(seconds, 1e-6):.1f} steps/s)"}
    handle = dict(type="splats", file="splats.ply", n=len(p["means"]), sh_degree=sh_degree,
                  coords=vh.get("coords"))
    return dict(outputs={"splats": handle}, info=info, images=["preview.jpg"] if (job.out_dir / "preview.jpg").is_file() else [])
