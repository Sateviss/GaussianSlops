"""Depth maps from AI models, points rendered into frames, and depth fused back into points (BLENDER_PLAN.md §7
Dense geometry): Monocular Depth, Render Points, Fill Depth, Prompt Depth, Fuse Depth, Multi-view Votes.

A Depth Maps handle: `depth/<capture>/<frame stem>.npy` per frame (float16, one channel, 0 = no data), keyed by
`<capture>/<frame stem>` like the Views' frames, plus `kind`: "relative" (Depth Anything V2: inverse depth up to
an unknown scale and shift, larger = closer) or "metric" (depth along the camera's z axis in the model's file
units). Every map covers its whole frame at its own size; cameras are the Views' (pinhole, undistorted), scaled
to the map's size.

Ref: notebooks/02_depth_prior.py (`predict_disparity`, `fit_inverse_depth`, `aligned_depth`, `cloud_depth`,
`average_down`, `depth_prompt`, `predict_prompted_depth`, `backproject`, `voxel_key`, `per_frame_voxels`,
`spill_voxels`, `fuse_bucket`, `multiview_votes`).
"""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..runtime import Job, JobError, node
from .sfm import points_keep

DEPTH_MODELS = {"SMALL": "depth-anything/Depth-Anything-V2-Small-hf",
                "BASE": "depth-anything/Depth-Anything-V2-Base-hf",
                "LARGE": "depth-anything/Depth-Anything-V2-Large-hf"}
PROMPT_MODELS = {"SMALL": "depth-anything/prompt-depth-anything-vits-hf",
                 "LARGE": "depth-anything/prompt-depth-anything-vitl-hf"}
VOXEL = np.dtype([("key", "<i8"), ("sx", "<f4", 3), ("sc", "<f4", 3), ("cnt", "<u4")])  # 36 bytes


def stem(name: str) -> str:
    return name.rsplit(".", 1)[0]


def scale_of(h: dict) -> float:
    m = np.asarray((h.get("coords") or {}).get("matrix", np.eye(4)), np.float64)
    return float(np.cbrt(abs(np.linalg.det(m[:3, :3])))) or 1.0


# ---- frames, cameras and depth files ----------------------------------------------------------------

def view_cameras(vh: dict) -> dict[str, dict]:
    """Frame key (`<capture>/<stem>`) → camera of a Views handle: K = fx fy cx cy, size (w, h), R = world from
    camera, C = centre (the model's file coordinates)."""
    with np.load(Path(vh["bake_dir"]) / vh["file"]) as z:
        names, R, C, K = z["names"], z["R"], z["C"], z["K"]
    return {stem(str(n)): dict(name=str(n), K=K[i, :4].astype(np.float64), size=(int(K[i, 4]), int(K[i, 5])),
                               R=R[i].astype(np.float64), C=C[i].astype(np.float64)) for i, n in enumerate(names)}


def view_files(vh: dict) -> dict[str, Path]:
    """Frame key → image file of a Views (or Frames) handle."""
    root = Path(vh.get("bake_dir") or "")
    return {stem(f"{c['id']}/{n}"): root / c["dir"] / n for c in vh.get("captures", []) for n in c.get("names", [])}


def depth_files(h: dict) -> dict[str, Path]:
    """Frame key → `.npy` of a Depth Maps handle."""
    root = Path(h.get("bake_dir") or "") / h.get("dir", "depth")
    return {k: root / f"{k}.npy" for k in h.get("keys", [])}


def read_depth(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)


def write_depth(path: Path, d: np.ndarray) -> None:
    """float16, written whole then renamed (a stopped bake never leaves half a map that a resume would keep)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16))
    os.replace(tmp, path)


def depth_handle(kind: str, keys: list[str], vh: dict | None, **extra) -> dict:
    return dict(type="depth_maps", kind=kind, dir="depth", keys=sorted(keys), n=len(keys),
                coords=(vh or {}).get("coords"), **extra)


def read_rgb(path: Path) -> np.ndarray:
    import cv2

    from ..images import read_image

    img = read_image(path)
    if img is None:
        raise JobError(f"can't read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def scaled_K(cam: dict, size: tuple[int, int]) -> np.ndarray:
    """fx fy cx cy for the camera's image resized to `size` (w, h)."""
    sx, sy = size[0] / cam["size"][0], size[1] / cam["size"][1]
    fx, fy, cx, cy = cam["K"]
    return np.array([fx * sx, fy * sy, cx * sx, cy * sy])


def map_size(cam: dict, long_side: int) -> tuple[int, int]:
    w, h = cam["size"]
    s = long_side / max(w, h)
    return max(1, round(w * s)), max(1, round(h * s))


def _need_cuda():
    import torch

    if not torch.cuda.is_available():
        raise JobError("no CUDA GPU visible to the worker's torch")


def load_model(job: Job, model_id: str):
    """(processor, network on the GPU) from Hugging Face; the weights download once into the model cache
    (the add-on preferences' Model Cache, else Hugging Face's own)."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    cache = job.tools.get("models") or None
    job.progress.set(message=f"loading {model_id.split('/')[-1]} (downloads once)")
    print(f"model {model_id}, cache {cache or 'Hugging Face default'}", flush=True)
    proc = AutoImageProcessor.from_pretrained(model_id, cache_dir=cache)
    net = AutoModelForDepthEstimation.from_pretrained(model_id, cache_dir=cache).cuda().eval()
    return proc, net


def _todo(job: Job, keys: list[str]) -> list[str]:
    """Keys whose map this bake hasn't written yet (a resumed bake keeps the finished ones)."""
    out = job.out_dir / "depth"
    return [k for k in keys if not (out / f"{k}.npy").is_file()]


def _run_frames(job: Job, keys: list[str], load, work, what: str) -> None:
    """`work(key, loaded)` for every key, `load(key)` running 4 ahead in threads."""
    todo = _todo(job, keys)
    done0 = len(keys) - len(todo)
    if done0:
        print(f"resuming: {done0:,} maps already written", flush=True)
    pool = ThreadPoolExecutor(int(job.perf.get("loader_threads", 4) or 4))
    ahead = [(k, pool.submit(load, k)) for k in todo[:8]]
    nxt = 8
    for i in range(len(todo)):
        k, fut = ahead.pop(0)
        if nxt < len(todo):
            ahead.append((todo[nxt], pool.submit(load, todo[nxt])))
            nxt += 1
        work(k, fut.result())
        job.progress.set(fraction=(done0 + i + 1) / max(len(keys), 1),
                         message=f"{what} {done0 + i + 1:,} of {len(keys):,}")
    pool.shutdown()


# ---- Monocular Depth ---------------------------------------------------------------------------------

def predict_disparity(proc, net, rgb: np.ndarray) -> np.ndarray:
    """Depth Anything V2 at the network's resolution (short side 518): relative inverse depth, larger = closer."""
    import torch
    from PIL import Image

    inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        out = net(**inputs).predicted_depth
    return out[0].float().cpu().numpy()


@node("monocular_depth")
def monocular_depth(job: Job) -> dict:
    """Depth Anything V2 on every frame of the Views: relative inverse depth (no scale), the hole filler of Fill
    Depth. On its own it smears nearby objects together across frames, so it never becomes points directly."""
    _need_cuda()
    vh = job.input("views")
    files = view_files(vh)
    model_id = DEPTH_MODELS.get(job.settings.get("model", "LARGE"), DEPTH_MODELS["LARGE"])
    proc, net = load_model(job, model_id)
    out = job.out_dir / "depth"
    _run_frames(job, list(files), lambda k: read_rgb(files[k]),
                lambda k, rgb: write_depth(out / f"{k}.npy", predict_disparity(proc, net, rgb)), "frame")
    return dict(outputs={"depth": depth_handle("relative", list(files), vh, model=model_id)},
                info={"maps": f"{len(files):,} relative depth maps ({model_id.split('/')[-1]})"})


# ---- Render Points -----------------------------------------------------------------------------------

def cloud_depth(xyz, cam: dict, size: tuple[int, int], footprint: float = 0.0, rmax: int = 4) -> np.ndarray:
    """Depth (file units, 0 = empty) of points `xyz` (torch, on the GPU) seen by `cam` at `size` (w, h): a z-buffer
    keeping the nearest point per cell. With `footprint` (a length) each point covers the cells that length spans
    at its depth (up to `rmax` each side), so near surfaces close up instead of letting points behind them show
    through the gaps; then a cell lying > 10 % behind the nearest of its 3×3 neighbours is dropped (background
    seen past the edge of a surface). Notebook 02 `cloud_depth`: on Home 0–2 % of cells > 10 % too far, against
    up to 38 % for a plain one-cell z-buffer."""
    import cv2
    import torch

    w, h = size
    fx, fy, cx, cy = scaled_K(cam, size)
    Rt = torch.as_tensor(cam["R"].T, dtype=xyz.dtype, device=xyz.device)  # camera from world
    C = torch.as_tensor(cam["C"], dtype=xyz.dtype, device=xyz.device)
    pc = (xyz - C) @ Rt.T
    z = pc[:, 2]
    ok = z > 1e-6
    u = fx * pc[:, 0] / z.clamp(min=1e-6) + cx
    v = fy * pc[:, 1] / z.clamp(min=1e-6) + cy
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[ok].long(), v[ok].long(), z[ok]
    zbuf = torch.full((h * w,), float("inf"), device=xyz.device)
    r = (0.5 * footprint * fx / z).long().clamp(0, rmax) if footprint > 0 else torch.zeros_like(u)
    for ri in range(int(r.max()) + 1 if len(r) else 0):
        m = r == ri
        um, vm, zm = u[m], v[m], z[m]
        for dy in range(-ri, ri + 1):
            for dx in range(-ri, ri + 1):
                uu, vv = um + dx, vm + dy
                k = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                zbuf.scatter_reduce_(0, vv[k] * w + uu[k], zm[k], "amin")
    d = zbuf.view(h, w).cpu().numpy()
    with np.errstate(over="ignore", invalid="ignore"):  # empty cells are inf
        front = d <= 1.1 * cv2.erode(d, np.ones((3, 3), np.uint8))
    return np.where(np.isfinite(d) & front, d, 0).astype(np.float32)


def seen_by_frame(ph: dict, keys: set[str]) -> dict[str, np.ndarray]:
    """Frame key → indices (into the points file) of the points whose track includes that frame (SfM points
    only; these are visible in the frame by construction, so nothing behind a wall leaks in)."""
    root = Path(ph["bake_dir"])
    with np.load(root / ph["file"]) as z:
        if "track" not in z.files:
            raise JobError("these Points have no tracks (only SfM points do): turn Seen Points Only off")
        track, views = z["track"], z["views"]
    with np.load(root / "cameras.npz") as z:
        names = [stem(str(n)) for n in z["names"]]
    pid = np.repeat(np.arange(len(views)), views)
    keep = points_keep(ph)
    if keep is not None:
        sel = keep[pid]
        pid, track = pid[sel], track[sel]
    order = np.argsort(track, kind="stable")
    pid, track = pid[order], track[order]
    bounds = np.searchsorted(track, np.arange(len(names) + 1))
    return {names[i]: pid[bounds[i]:bounds[i + 1]] for i in range(len(names)) if names[i] in keys}


@node("render_points")
def render_points(job: Job) -> dict:
    """The Points' depth seen from every frame of the Views: measured depth with holes, at a small size (the
    prompt size Prompt Depth Anything was trained with: 256 px long side, like a phone's LiDAR)."""
    import torch

    _need_cuda()
    s = job.settings
    vh, ph = job.input("views"), job.input("points")
    cams = view_cameras(vh)
    long_side = int(s.get("long_side", 256))
    footprint = float(s.get("point_size", 0.0)) / scale_of(vh)  # scene length → file units
    with np.load(Path(ph["bake_dir"]) / ph["file"]) as z:
        xyz_all = z["xyz"].astype(np.float32)
    seen = seen_by_frame(ph, set(cams)) if s.get("seen_only", True) else None
    keep = points_keep(ph)
    xyz_gpu = torch.from_numpy(xyz_all if keep is None or seen is not None else xyz_all[keep]).cuda()
    out = job.out_dir / "depth"
    keys, shares = [], []
    todo = set(_todo(job, list(cams)))
    for i, (k, cam) in enumerate(sorted(cams.items())):
        keys.append(k)
        if k in todo:
            pts = xyz_gpu if seen is None else xyz_gpu[torch.from_numpy(seen.get(k, np.zeros(0, np.int64))).cuda()]
            d = cloud_depth(pts, cam, map_size(cam, long_side), footprint)
            shares.append(float((d > 0).mean()))
            write_depth(out / f"{k}.npy", d)
        if i % 20 == 0:
            job.progress.set(fraction=(i + 1) / len(cams), message=f"frame {i + 1:,} of {len(cams):,}")
    info = {"maps": f"{len(keys):,} at {long_side} px long side"}
    if shares:
        info["measured"] = f"median {np.median(shares):.1%} of the cells per frame"
    return dict(outputs={"depth": depth_handle("metric", keys, vh)}, info=info)


# ---- Fill Depth --------------------------------------------------------------------------------------

def fit_inverse_depth(disp: np.ndarray, z: np.ndarray, iters: int = 4) -> dict:
    """Robust least squares for 1/z ≈ scale·disp + shift (Depth Anything V2 is affine-invariant in inverse depth).
    Each pass drops residuals beyond 3 × the robust spread (MAD)."""
    ok = (z > 0) & np.isfinite(disp)
    if ok.sum() < 30:
        return dict(scale=0.0, shift=0.0, n=int(ok.sum()), inliers=0, rel_err=np.inf)
    A = np.stack([disp[ok], np.ones(ok.sum())], 1).astype(np.float64)
    w = 1.0 / z[ok].astype(np.float64)
    keep = np.ones(len(w), bool)
    for _ in range(iters):
        (s, t), *_ = np.linalg.lstsq(A[keep], w[keep], rcond=None)
        r = A @ (s, t) - w
        mad = 1.4826 * np.median(np.abs(r[keep])) + 1e-12
        keep = np.abs(r) < 3 * mad
    pred = A @ (s, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(1.0 / pred - z[ok]) / z[ok]
    rel_err = float(np.median(np.where(pred > 0, rel, np.inf)))
    return dict(scale=float(s), shift=float(t), n=int(ok.sum()), inliers=int(keep.sum()),
                rel_err=rel_err if s > 0 else np.inf)


def aligned_depth(disp: np.ndarray, fit: dict) -> np.ndarray:
    """Depth from relative inverse depth and a fit; NaN where the fit gives no valid depth."""
    inv = fit["scale"] * disp + fit["shift"]
    with np.errstate(divide="ignore"):
        return np.where(inv > 1e-9, 1.0 / inv, np.nan).astype(np.float32)


def average_down(depth: np.ndarray, long_side: int) -> np.ndarray:
    """A depth map (0 = hole) averaged down to `long_side` over its valid pixels only (a cell needs ≥ 5 % valid
    pixels, else it stays a hole). Maps already that small are returned as they are."""
    import cv2

    h, w = depth.shape
    if max(w, h) <= long_side:
        return depth
    s = long_side / max(w, h)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    valid = depth > 0
    num = cv2.resize(np.where(valid, depth, 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    den = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return np.where(den > 0.05, num / np.maximum(den, 1e-6), 0).astype(np.float32)


def depth_prompt(measured: np.ndarray, disp: np.ndarray, min_cells: int = 30):
    """A hole-free prompt from measured depth (0 = hole): holes filled with the relative map fitted to this
    frame's measured cells, everything clipped to their 1st–99th percentile (Prompt Depth Anything rescales its
    output to the prompt's min/max, so the prompt must have no holes or outliers). Returns (prompt, measured
    share, fit) or (None, share, None) when fewer than `min_cells` cells were measured."""
    import cv2

    ok = measured > 0
    if ok.sum() < min_cells:
        return None, float(ok.mean()), None
    h, w = measured.shape
    lo, hi = np.percentile(measured[ok], [1, 99])
    d_low = cv2.resize(disp, (w, h), interpolation=cv2.INTER_AREA)
    fit = fit_inverse_depth(d_low[ok], measured[ok])
    filled = np.where(ok, measured, aligned_depth(d_low, fit))
    filled = np.where(np.isfinite(filled), filled, hi)
    return np.clip(filled, lo, hi).astype(np.float32), float(ok.mean()), fit


@node("fill_depth")
def fill_depth(job: Job) -> dict:
    """Measured depth (Render Points) with its holes filled by the relative maps (Monocular Depth), fitted per
    frame: the hole-free prompt Prompt Depth Anything needs. Frames with too little measured depth are left out."""
    mh, rh = job.input("measured"), job.input("relative")
    if mh.get("kind") != "metric" or rh.get("kind") != "relative":
        raise JobError("Measured takes metric depth (Render Points), Relative takes Monocular Depth")
    mf, rf = depth_files(mh), depth_files(rh)
    keys = sorted(set(mf) & set(rf))
    if not keys:
        raise JobError("the two Depth Maps share no frame: make both from the same Views")
    min_cells = int(job.settings.get("min_cells", 30))
    long_side = int(job.settings.get("long_side", 256))
    out = job.out_dir / "depth"
    done, skipped, shares, errs = [], [], [], []
    for i, k in enumerate(keys):
        p = out / f"{k}.npy"
        if p.is_file():
            done.append(k)
            continue
        prompt, share, fit = depth_prompt(average_down(read_depth(mf[k]), long_side), read_depth(rf[k]), min_cells)
        shares.append(share)
        if prompt is None:
            skipped.append(k)
            continue
        errs.append(fit["rel_err"])
        write_depth(p, prompt)
        done.append(k)
        if i % 20 == 0:
            job.progress.set(fraction=(i + 1) / len(keys), message=f"frame {i + 1:,} of {len(keys):,}")
    info = {"maps": f"{len(done):,} filled"}
    if shares:
        info["measured"] = f"median {np.median(shares):.1%} of the cells"
    if errs:
        info["fit"] = f"median {np.median(errs):.1%} relative error on the measured cells"
    if skipped:
        info["_skipped"] = f"⚠ {len(skipped):,} frames had fewer than {min_cells} measured cells: left out"
    return dict(outputs={"depth": depth_handle("metric", done, mh)}, info=info)


# ---- Prompt Depth ------------------------------------------------------------------------------------

def predict_prompted_depth(proc, net, rgb: np.ndarray, prompt: np.ndarray) -> np.ndarray:
    """Prompt Depth Anything: depth at the network's resolution from a photo and a coarse hole-free depth prompt
    (same units out as in)."""
    import torch
    from PIL import Image

    inputs = proc(images=Image.fromarray(rgb), prompt_depth=prompt, prompt_scale_to_meter=1.0,
                  return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = net(**inputs).predicted_depth
    return out[0].float().cpu().numpy()


@node("prompt_depth")
def prompt_depth(job: Job) -> dict:
    """Prompt Depth Anything on every frame that has a prompt (Fill Depth): sharp, full-frame depth at the
    prompt's scale."""
    _need_cuda()
    vh, ph = job.input("views"), job.input("prompt")
    if ph.get("kind") != "metric":
        raise JobError("the prompt must be metric depth (Fill Depth)")
    files, prompts = view_files(vh), depth_files(ph)
    keys = sorted(set(files) & set(prompts))
    if not keys:
        raise JobError("the prompt's frames aren't in these Views: make the prompt from the same Views")
    model_id = PROMPT_MODELS.get(job.settings.get("model", "LARGE"), PROMPT_MODELS["LARGE"])
    proc, net = load_model(job, model_id)
    out = job.out_dir / "depth"
    _run_frames(job, keys, lambda k: (read_rgb(files[k]), read_depth(prompts[k])),
                lambda k, x: write_depth(out / f"{k}.npy", predict_prompted_depth(proc, net, *x)), "frame")
    return dict(outputs={"depth": depth_handle("metric", keys, vh, model=model_id)},
                info={"maps": f"{len(keys):,} depth maps ({model_id.split('/')[-1]})"})


# ---- Fuse Depth --------------------------------------------------------------------------------------

def backproject(cam: dict, depth: np.ndarray, rgb: np.ndarray, stride: int, edge: float):
    """World points (file units) + colours from a metric depth map on a `stride` grid. Drops empty cells and depth
    edges (|∇ log depth| > `edge` per map pixel, where foreground and background blur together)."""
    import cv2

    h, w = depth.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        logd = np.log(np.where(depth > 0, depth, np.nan))
        gy, gx = np.gradient(logd)
        bad = ~np.isfinite(logd) | (np.maximum(np.abs(gx), np.abs(gy)) > edge)
    v, u = np.mgrid[stride // 2:h:stride, stride // 2:w:stride]
    keep = ~bad[v, u]
    u, v = u[keep], v[keep]
    d = depth[v, u].astype(np.float64)
    fx, fy, cx, cy = scaled_K(cam, (w, h))
    pc = np.stack([(u + 0.5 - cx) / fx * d, (v + 0.5 - cy) / fy * d, d], 1)
    xyz = pc @ cam["R"].T + cam["C"]
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    return xyz.astype(np.float32), small[v, u]


def voxel_key(xyz: np.ndarray, voxel: float) -> np.ndarray:
    k = np.floor(xyz / voxel).astype(np.int64) + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def per_frame_voxels(xyz, rgb, voxel):
    """One frame's points as one entry per voxel (sums of positions/colours + count), so a voxel's final entry
    count = the number of frames that saw it."""
    key, inv = np.unique(voxel_key(xyz, voxel), return_inverse=True)
    cnt = np.bincount(inv)
    sx = np.stack([np.bincount(inv, xyz[:, i]) for i in range(3)], 1)
    sc = np.stack([np.bincount(inv, rgb[:, i].astype(np.float64)) for i in range(3)], 1)
    return key, sx, sc, cnt


def spill_voxels(files: list, key, sx, sc, cnt) -> int:
    """Append one frame's voxels to bucket files (voxel key modulo the number of files), so every entry of a
    voxel lands in the same bucket and fusing thousands of frames never holds them all in memory."""
    rec = np.empty(len(key), VOXEL)
    rec["key"], rec["sx"], rec["sc"], rec["cnt"] = key, sx, sc, cnt
    b = key % len(files)
    order = np.argsort(b, kind="stable")
    rec, b = rec[order], b[order]
    bounds = np.searchsorted(b, np.arange(len(files) + 1))
    for i, f in enumerate(files):
        f.write(rec[bounds[i]:bounds[i + 1]].tobytes())
    return len(key)


def fuse_bucket(path: Path, min_views: int):
    """Points of one bucket: entries of a voxel merged, voxels seen by ≥ min_views frames kept, mean position and
    colour. Returns (xyz, rgb, views, ijk = the voxels' integer indices)."""
    d = np.fromfile(path, VOXEL)
    if not len(d):
        return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), np.zeros(0, np.int32),
                np.zeros((0, 3), np.int32))
    uk, inv = np.unique(d["key"], return_inverse=True)
    views = np.bincount(inv)
    keep = views >= min_views
    n = np.bincount(inv, d["cnt"])[keep]
    xyz = np.stack([np.bincount(inv, d["sx"][:, i])[keep] for i in range(3)], 1) / n[:, None]
    rgb = np.stack([np.bincount(inv, d["sc"][:, i])[keep] for i in range(3)], 1) / n[:, None]
    return (xyz.astype(np.float32), rgb.round().clip(0, 255).astype(np.uint8), views[keep].astype(np.int32),
            voxel_index(uk[keep]))


def voxel_index(key: np.ndarray) -> np.ndarray:
    """`voxel_key` back to integer voxel indices (i, j, k): voxel (i, j, k) spans [i, i + 1) × voxel size."""
    m = (1 << 21) - 1
    return (np.stack([(key >> 42) & m, (key >> 21) & m, key & m], 1) - (1 << 20)).astype(np.int32)


@node("fuse_depth")
def fuse_depth(job: Job) -> dict:
    """Metric depth maps → one voxel grid: every frame's depth back-projected through its camera (depth edges
    dropped), one entry per voxel per frame, voxels seen by enough frames kept (mean position and colour). Frames'
    voxels spill to 32 bucket files in the bake and are merged one bucket at a time (all frames at once ran out of
    memory in the notebooks), then removed. The kept voxels are the Volume output: their indices `ijk` on the voxel
    grid, mean positions `xyz` (Volume to Points), colours and view counts."""
    s = job.settings
    dh, vh = job.input("depth"), job.input("views")
    if dh.get("kind") != "metric":
        raise JobError("Fuse Depth needs metric depth (Render Points, Fill Depth, Prompt Depth), not relative")
    cams, files, maps = view_cameras(vh), view_files(vh), depth_files(dh)
    keys = sorted(set(cams) & set(maps))
    if not keys:
        raise JobError("the depth maps' frames aren't in these Views: link the Views they were made from")
    stride, edge = int(s.get("stride", 4)), float(s.get("edge", 0.05))
    voxel = float(s.get("voxel", 0.01)) / scale_of(vh)  # scene length → file units
    min_views = int(s.get("min_views", 3))
    spill = job.out_dir / "spill"
    shutil.rmtree(spill, ignore_errors=True)  # leftovers of a stopped bake
    spill.mkdir(parents=True)
    buckets = [open(spill / f"{b:02d}.bin", "wb") for b in range(32)]
    entries = 0
    try:
        pool = ThreadPoolExecutor(int(job.perf.get("loader_threads", 4) or 4))
        load = lambda k: (read_depth(maps[k]), read_rgb(files[k]))
        ahead = [(k, pool.submit(load, k)) for k in keys[:8]]
        nxt = 8
        for i in range(len(keys)):
            k, fut = ahead.pop(0)
            if nxt < len(keys):
                ahead.append((keys[nxt], pool.submit(load, keys[nxt])))
                nxt += 1
            depth, rgb = fut.result()
            xyz, col = backproject(cams[k], depth, rgb, stride, edge)
            if len(xyz):
                entries += spill_voxels(buckets, *per_frame_voxels(xyz, col, voxel))
            job.progress.set(fraction=0.8 * (i + 1) / len(keys),
                             message=f"back-projecting frame {i + 1:,} of {len(keys):,} · {entries:,} voxel entries")
        pool.shutdown()
    finally:
        for f in buckets:
            f.close()
    parts = []
    for b, p in enumerate(sorted(spill.glob("*.bin"))):
        parts.append(fuse_bucket(p, min_views))
        job.progress.set(fraction=0.8 + 0.2 * (b + 1) / 32, message=f"merging voxel bucket {b + 1} of 32")
    shutil.rmtree(spill, ignore_errors=True)
    xyz = np.concatenate([p[0] for p in parts])
    rgb = np.concatenate([p[1] for p in parts])
    views = np.concatenate([p[2] for p in parts])
    ijk = np.concatenate([p[3] for p in parts])
    # Volume to Points reads the same file as Points (xyz, rgb, views).
    np.savez(job.out_dir / "voxels.npz", xyz=xyz, rgb=rgb, views=views, ijk=ijk)
    info = {"voxels": f"{len(xyz):,} (seen by ≥ {min_views} of {len(keys):,} frames)",
            "voxel entries": f"{entries:,} ({entries * VOXEL.itemsize / 2**30:.1f} GB spilled)"}
    if len(views):
        info["views"] = f"median {int(np.median(views))} frames per voxel"
    volume = dict(type="volume", file="voxels.npz", n=len(xyz), voxel=voxel, grids={"views": "int", "color": "vector"},
                  coords=vh.get("coords"))
    return dict(outputs={"volume": volume}, info=info)


# ---- Multi-view Votes --------------------------------------------------------------------------------

def frame_votes(xyz, cam: dict, depth: np.ndarray, full, empty, tol: float, free: float,
                chunk: int = 1 << 23) -> None:
    """Adds one frame's votes to `full` / `empty` (int32 per point, torch, on the points' device). A point
    projected into the frame is full when the frame's depth at that pixel is within `tol` (relative) of the
    point's depth; empty when even the nearest depth in the 3×3 pixels around is more than `free` (relative)
    farther, so the frame's ray passes through it (the 3×3 spares points on a foreground edge that land next to
    the silhouette). Depth 0 = no data: no vote; points behind the surface or off the frame get none either.
    The map may be at any size (the camera is scaled to it). Notebook 02 `multiview_votes`."""
    import torch

    h, w = depth.shape
    d = torch.from_numpy(depth).to(xyz.device)
    near = -torch.nn.functional.max_pool2d(-torch.where(d > 0, d, torch.inf)[None, None], 3, 1, 1)[0, 0]
    fx, fy, cx, cy = scaled_K(cam, (w, h))
    Rt = torch.as_tensor(cam["R"].T, dtype=xyz.dtype, device=xyz.device)  # camera from world
    C = torch.as_tensor(cam["C"], dtype=xyz.dtype, device=xyz.device)
    for s in range(0, len(xyz), chunk):
        pc = (xyz[s:s + chunk] - C) @ Rt.T
        z = pc[:, 2]
        u = fx * pc[:, 0] / z.clamp(min=1e-6) + cx
        v = fy * pc[:, 1] / z.clamp(min=1e-6) + cy
        idx = ((z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)).nonzero().squeeze(1)
        z, ui, vi = z[idx], u[idx].long(), v[idx].long()
        dm, dn = d[vi, ui], near[vi, ui]
        full.index_add_(0, idx + s, ((dm > 0) & ((z - dm).abs() < tol * dm)).int())
        empty.index_add_(0, idx + s, (torch.isfinite(dn) & (z < dn * (1 - free))).int())


@node("multiview_votes")
def multiview_votes(job: Job) -> dict:
    """Every frame's depth map votes on every point (or voxel: its mean position): full (the frame's surface is
    there) or empty (the frame sees past it). Arrays on the input: Full, Empty and Empty Share = empty / (full +
    empty), 0 without votes. Compare → Filter Volume / Filter Points removes what most frames see through."""
    import torch

    s = job.settings
    ph = job.input("volume", required=False) or job.input("points", required=False)
    dh, vh = job.input("depth"), job.input("views")
    if not ph:
        raise JobError("link a Volume or Points")
    if dh.get("kind") != "metric":
        raise JobError("Multi-view Votes needs metric depth (Render Points, Fill Depth, Prompt Depth), not relative")
    proot, vroot = ((h.get("coords") or {}).get("root") for h in (ph, vh))
    if proot and vroot and proot != vroot:
        raise JobError("the Points/Volume and the Views come from different models")
    cams, maps = view_cameras(vh), depth_files(dh)
    keys = sorted(set(cams) & set(maps))
    if not keys:
        raise JobError("the depth maps' frames aren't in these Views: link the Views they were made from")
    tol, free = float(s.get("tolerance", 0.05)), float(s.get("free", 0.1))
    with np.load(Path(ph["bake_dir"]) / ph["file"]) as z:
        xyz = z["xyz"].astype(np.float64)
    keep = points_keep(ph)
    if keep is not None:
        xyz = xyz[keep]
    m = np.linalg.inv(coords_matrix(vh)) @ coords_matrix(ph)  # the points' file coordinates → the cameras'
    xyz = xyz @ m[:3, :3].T + m[:3, 3]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pts = torch.from_numpy(xyz.astype(np.float32)).to(dev)
    full = torch.zeros(len(pts), dtype=torch.int32, device=dev)
    empty = torch.zeros_like(full)
    noun = "voxels" if ph.get("type") == "volume" else "points"
    with ThreadPoolExecutor(int(job.perf.get("loader_threads", 4) or 4)) as pool:
        for i, d in enumerate(pool.map(lambda k: read_depth(maps[k]), keys)):  # map reads ahead in order
            frame_votes(pts, cams[keys[i]], d, full, empty, tol, free)
            if i % 20 == 0 or i + 1 == len(keys):
                job.progress.set(fraction=(i + 1) / len(keys),
                                 message=f"frame {i + 1:,} of {len(keys):,} voting on {len(pts):,} {noun}")
    full, empty = full.cpu().numpy(), empty.cpu().numpy()
    votes = full + empty
    share = np.where(votes > 0, empty / np.maximum(votes, 1), 0.0).astype(np.float32)
    np.savez(job.out_dir / "votes.npz", full=full, empty=empty, share=share)
    info = {noun: f"{len(share):,} · {len(keys):,} frames voting"}
    if len(share):
        info["empty share"] = (f"median {np.median(share):.0%} · > 25 %: {(share > 0.25).mean():.1%} · "
                               f"> 50 %: {(share > 0.5).mean():.1%} of the {noun}")
        info["no votes"] = f"{(votes == 0).mean():.1%} of the {noun}"
    outs = {k: dict(type="array", domain=ph["hash"], dtype=dt, groups=[dict(id="all", n=len(share),
                                                                           file="votes.npz", key=k)])
            for k, dt in (("full", "int"), ("empty", "int"), ("share", "float"))}
    return dict(outputs=outs, info=info)


def coords_matrix(h: dict) -> np.ndarray:
    return np.asarray((h.get("coords") or {}).get("matrix", np.eye(4)), np.float64)


# ---- PatchMatch --------------------------------------------------------------------------------------

def read_colmap_array(path: Path) -> np.ndarray:
    """A COLMAP dense map (`stereo/depth_maps/*.bin`): text header `width&height&channels&`, then float32 in
    column-major order. Depth in the model's units, 0 = no depth."""
    with open(path, "rb") as f:
        header = b""
        while header.count(b"&") < 3:
            header += f.read(1)
        w, h, c = map(int, header.split(b"&")[:3])
        data = np.fromfile(f, np.float32)
    return data.reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze()


def stereo_frames(rec) -> tuple[list[str], list[str]]:
    """(frames with at least one 3D point another frame also sees, frames without). COLMAP's `__auto__` source
    selection picks by shared points and aborts the whole run on a frame that has none."""
    ok, alone = [], []
    for iid in sorted(rec.reg_image_ids(), key=lambda i: rec.image(i).name):
        im = rec.image(iid)
        shared = any(rec.point3D(p.point3D_id).track.length() > 1 for p in im.points2D if p.has_point3D())
        (ok if shared else alone).append(im.name)
    return ok, alone


@node("patch_match")
def patch_match(job: Job) -> dict:
    """COLMAP's PatchMatch stereo (the CUDA binary; pycolmap's CPU wheel has none) on every frame of the Views:
    measured depth where the photos agree, holes elsewhere. A COLMAP workspace in the bake (`images/` = a link to or
    copy of the frames, `sparse/` = the Views' model, `stereo/`); a photometric pass, then the geometric pass
    (consistent across frames). The geometric maps become Depth Maps; the copied frames and the photometric maps
    are removed afterwards. A resumed bake skips the maps COLMAP finished. ≈ 4 s per frame per pass at 800 px."""
    import pycolmap

    from .sfm import counter, link_or_copy

    s = job.settings
    vh = job.input("views")
    rec = pycolmap.Reconstruction(str(Path(vh["bake_dir"]) / vh["model"]))
    files = view_files(vh)
    names, alone = stereo_frames(rec)
    names = [n for n in names if stem(n) in files]
    if not names:
        raise JobError("no frame of the Views shares points with another one")
    ws = job.out_dir
    job.progress.set(message="setting up the COLMAP workspace", fraction=0.0)
    by_dir: dict[tuple[Path, Path], list[str]] = {}
    for n in names:  # images/<model name> must show each frame's file
        src = files[stem(n)]
        cap, _, file = n.rpartition("/")
        if src.name != file:
            raise JobError(f"model frame {n} has no file of the same name in the Views")
        by_dir.setdefault((src.parent, ws / "images" / cap), []).append(file)
    how = {link_or_copy(a, b, fs) for (a, b), fs in by_dir.items()}
    (ws / "sparse").mkdir(parents=True, exist_ok=True)
    rec.write(str(ws / "sparse"))
    for d in ("depth_maps", "normal_maps", "consistency_graphs"):
        for n in names:
            (ws / "stereo" / d / n).parent.mkdir(parents=True, exist_ok=True)
    sources = int(s.get("sources", 10))
    (ws / "stereo" / "patch-match.cfg").write_text("".join(f"{n}\n__auto__, {sources}\n" for n in names))
    (ws / "stereo" / "fusion.cfg").write_text("".join(f"{n}\n" for n in names))
    common = {"workspace_path": ws, "workspace_format": "COLMAP",
              "PatchMatchStereo.max_image_size": int(s.get("max_image_size", 800)),
              "PatchMatchStereo.gpu_index": int(job.perf.get("gpu_index", 0) or 0),
              "PatchMatchStereo.cache_size": int(job.perf.get("cache_size", 8) or 8),
              "PatchMatchStereo.allow_missing_files": True}
    from .sfm import colmap

    passes = [False, True] if s.get("geometric", True) else [False]
    for k, geom in enumerate(passes):
        what = "geometric" if geom else "photometric"
        job.progress.set(message=f"PatchMatch, {what} pass ({k + 1} of {len(passes)})",
                         fraction=k / len(passes))
        on = counter(job)

        def on_line(line, k=k, what=what):
            on(line)
            if "Processing view" in line:
                parts = line.split("Processing view", 1)[1].split()
                if len(parts) >= 3 and parts[0].isdigit() and parts[2].isdigit():
                    i, n = int(parts[0]), int(parts[2])
                    job.progress.set(fraction=(k + i / max(n, 1)) / len(passes),
                                     message=f"PatchMatch, {what} pass: frame {i:,} of {n:,}")

        colmap(job, "patch_match_stereo", {**common, "PatchMatchStereo.geom_consistency": geom}, on_line=on_line)
    kind = "geometric" if passes[-1] else "photometric"
    job.progress.set(message="converting the depth maps", fraction=0.98)
    keys, missing = [], []
    for n in names:
        b = ws / "stereo" / "depth_maps" / f"{n}.{kind}.bin"
        if not b.is_file():
            missing.append(n)
            continue
        write_depth(ws / "depth" / f"{stem(n)}.npy", read_colmap_array(b))
        keys.append(stem(n))
    if "copied" in how:
        shutil.rmtree(ws / "images", ignore_errors=True)
    if kind == "geometric":
        for d in ("depth_maps", "normal_maps"):
            for p in (ws / "stereo" / d).rglob("*.photometric.bin"):
                p.unlink()
    if not keys:
        raise JobError("COLMAP wrote no depth maps (see log)")
    info = {"maps": f"{len(keys):,} {kind} depth maps at ≤ {common['PatchMatchStereo.max_image_size']} px"}
    if alone:
        info["_alone"] = f"⚠ {len(alone):,} frames share no points with another frame: left out"
    if missing:
        info["_missing"] = f"⚠ {len(missing):,} frames got no depth map"
    return dict(outputs={"depth": depth_handle("metric", keys, vh)}, info=info)
