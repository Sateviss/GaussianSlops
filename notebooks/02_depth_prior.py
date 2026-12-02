import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="02 · Depth prior → dense init points",
)

with app.setup:
    import hashlib
    import json
    import threading
    import time
    from pathlib import Path

    import cv2
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import pycolmap
    import torch
    import trimesh
    import viser
    import wurlitzer
    from PIL import Image
    from plotly.subplots import make_subplots
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    DEPTH_MODELS = {
        "Depth Anything V2 Large": "depth-anything/Depth-Anything-V2-Large-hf",
        "Depth Anything V2 Base": "depth-anything/Depth-Anything-V2-Base-hf",
        "Depth Anything V2 Small": "depth-anything/Depth-Anything-V2-Small-hf",
    }
    LOADED_MODELS = {}

    # COLMAP logs through glog to stderr; run_colmap() captures it into a log file per call.
    pycolmap.logging.minloglevel = 0
    pycolmap.logging.logtostderr = True


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Dense starting points for gsplat

    Blank walls and floors get almost no COLMAP points (nothing to match), so gsplat has nothing
    to grow splats from there. This notebook makes dense points from real measurements:

    1. **COLMAP dense stereo (PatchMatch)** measures depth by matching neighbouring views and fuses the
       depth maps into points that several views agree on: sharp, but with holes on blank surfaces.
    2. **Prompt Depth Anything** turns each frame into full metric depth, prompted with what PatchMatch
       measured (the fused cloud seen from that frame), so it fills the holes in agreement with stereo.
       Depth Anything V2 only fills what is still missing in a prompt, fitted to that frame's measurements
       (on its own, one scale per frame, it was too unstable to fuse).

    Step 5 cuts out things that moved during the capture (you, people): 3D shapes placed in the viewer remove
    the points inside them and become 2D masks that notebook 03 leaves out of the training loss.
    Step 6 writes the chosen clouds into one PLY for notebook 03.
    Input: an undistorted dataset from notebook 01, step 10 (scaled to metres in step 8 and pruned of floaters in step 9 if those were applied).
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


@app.function
def short_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Writes `runs/<step>.json` and appends to `runs/history.jsonl` (same format as notebook 01), so every run is on record.
    """)


@app.function
def log_step(scene_dir: Path, step: str, params: dict, result: dict) -> None:
    """Machine-readable record of each step (latest per step + full history), as in notebook 01."""
    runs = Path(scene_dir) / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    rec = dict(step=step, time=time.strftime("%Y-%m-%d %H:%M:%S"), params=params, result=result)
    (runs / f"{step}.json").write_text(json.dumps(rec, indent=2, default=str))
    with open(runs / "history.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads this scene's saved UI settings from `data/<scene>/settings.json`.
    """)


@app.function
def load_settings(scene_dir, section: str) -> dict:
    f = Path(scene_dir) / "settings.json"
    return json.loads(f.read_text()).get(section, {}) if f.exists() else {}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Saves UI settings to `settings.json` so they come back after a restart.
    """)


@app.function
def save_settings(scene_dir, section: str, values: dict) -> None:
    f = Path(scene_dir) / "settings.json"
    data = json.loads(f.read_text()) if f.exists() else {}
    if data.get(section) != values:
        data[section] = values
        f.write_text(json.dumps(data, indent=2, default=str))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads an image as RGB (OpenCV reads BGR).
    """)


@app.function
def read_rgb(path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Runs Depth Anything V2 on one image on the GPU. Loads the weights once per kernel; returns relative inverse depth at the network's resolution.
    """)


@app.function
def predict_disparity(model_id: str, rgb: np.ndarray) -> np.ndarray:
    """Depth Anything V2 output at the network's resolution (short side 518): relative inverse
    depth, larger = closer. Weights are downloaded from Hugging Face on first use."""
    if model_id not in LOADED_MODELS:
        LOADED_MODELS[model_id] = (
            AutoImageProcessor.from_pretrained(model_id),
            AutoModelForDepthEstimation.from_pretrained(model_id).cuda().eval(),
        )
    processor, net = LOADED_MODELS[model_id]
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt").to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        out = net(**inputs).predicted_depth
    return out[0].float().cpu().numpy()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Fits scale + shift so the prediction matches the COLMAP depths (robust least squares, outliers dropped); returns the fit and its median relative error.
    """)


@app.function
def fit_inverse_depth(disp: np.ndarray, z: np.ndarray, iters: int = 4) -> dict:
    """Robust least squares for 1/z ≈ scale·disp + shift (Depth Anything V2 is affine-invariant
    in inverse depth). Each pass drops residuals beyond 3 × the robust spread (MAD)."""
    ok = (z > 0) & np.isfinite(disp)
    if ok.sum() < 30:
        return dict(scale=0.0, shift=0.0, n=int(ok.sum()), inliers=0, rel_err=np.inf)
    A = np.stack([disp[ok], np.ones(ok.sum())], 1)
    w = 1.0 / z[ok]
    keep = np.ones(len(w), bool)
    for _ in range(iters):
        (s, t), *_ = np.linalg.lstsq(A[keep], w[keep], rcond=None)
        r = A @ (s, t) - w
        mad = 1.4826 * np.median(np.abs(r[keep])) + 1e-12
        keep = np.abs(r) < 3 * mad
    pred = A @ (s, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(1.0 / pred - z[ok]) / z[ok]
    rel_err = float(np.median(rel)) if s > 0 and (pred > 0).all() else float(np.median(np.where(pred > 0, rel, np.inf)))
    return dict(scale=float(s), shift=float(t), n=int(ok.sum()), inliers=int(keep.sum()),
                rel_err=rel_err if s > 0 else np.inf)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Turns the network output into depth in model units, using one frame's fit.
    """)


@app.function
def aligned_depth(disp: np.ndarray, fit: dict) -> np.ndarray:
    """Metric (model-unit) depth from the network output; NaN where the fit gives no valid depth."""
    inv = fit["scale"] * disp + fit["shift"]
    with np.errstate(divide="ignore"):
        return np.where(inv > 1e-9, 1.0 / inv, np.nan).astype(np.float32)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Turns an aligned depth map into coloured 3D points through the camera pose, skipping depth edges and far background.
    """)


@app.function
def backproject(image, camera, depth: np.ndarray, rgb: np.ndarray, stride: int,
                edge_thresh: float, far: float):
    """3D points (world) + colours from an aligned depth map on a `stride` grid of the network
    resolution. Drops depth edges (|∇ log depth| > edge_thresh per network pixel, where foreground
    and background blur together) and anything farther than `far`. Pixels become rays through
    pycolmap's camera model, so any COLMAP camera works (PINHOLE after undistortion)."""
    h, w = depth.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        logd = np.log(depth)
        gy, gx = np.gradient(logd)
        bad = ~np.isfinite(logd) | (np.maximum(np.abs(gx), np.abs(gy)) > edge_thresh) | (depth > far)
    v, u = np.mgrid[stride // 2:h:stride, stride // 2:w:stride]
    keep = ~bad[v, u]
    u, v = u[keep], v[keep]
    d = depth[v, u]
    xy = np.stack([(u + 0.5) * camera.width / w, (v + 0.5) * camera.height / h], 1)
    rays = np.column_stack([camera.cam_from_img(xy), np.ones(len(xy))])
    xyz = image.cam_from_world().inverse() * (rays * d[:, None])
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    return xyz.astype(np.float32), small[v, u]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Packs voxel grid coordinates into one integer per point, for fast grouping.
    """)


@app.function
def voxel_key(xyz: np.ndarray, voxel: float) -> np.ndarray:
    k = np.floor(xyz / voxel).astype(np.int64) + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reduces one frame's points to one entry per voxel, so each frame counts once per voxel.
    """)


@app.function
def per_frame_voxels(xyz, rgb, voxel):
    """Collapse one frame's points to one entry per voxel (sum of positions/colours + count), so a
    voxel's final entry count = number of frames that saw it."""
    key, inv = np.unique(voxel_key(xyz, voxel), return_inverse=True)
    cnt = np.bincount(inv)
    sx = np.stack([np.bincount(inv, xyz[:, i]) for i in range(3)], 1)
    sc = np.stack([np.bincount(inv, rgb[:, i].astype(np.float64)) for i in range(3)], 1)
    return key, sx, sc, cnt


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Appends one frame's voxels to bucket files on disk (split by voxel key), so fusing thousands of frames never holds them all in memory.
    """)


@app.function
def spill_voxels(files: list, key, sx, sc, cnt) -> int:
    """Append one frame's voxels (from `per_frame_voxels`) to `files` (open binary files), voxel key modulo
    the number of files picking the file, so every entry of a voxel lands in the same bucket. Record: key
    (int64), Σ position and Σ colour (float32 × 3 each), point count (uint32) = 36 bytes. Returns the
    number of entries written."""
    rec = np.empty(len(key), np.dtype([("key", "<i8"), ("sx", "<f4", 3), ("sc", "<f4", 3), ("cnt", "<u4")]))
    rec["key"], rec["sx"], rec["sc"], rec["cnt"] = key, sx, sc, cnt
    b = key % len(files)
    order = np.argsort(b, kind="stable")
    rec, b = rec[order], b[order]
    bounds = np.searchsorted(b, np.arange(len(files) + 1))
    for i, f in enumerate(files):
        f.write(rec[bounds[i]:bounds[i + 1]].tobytes())
    return len(key)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Fuses one bucket file: merges each voxel's entries from all frames, keeps voxels seen by enough frames, and averages position and colour.
    """)


@app.function
def fuse_bucket(path, min_views: int):
    """Points from one `spill_voxels` bucket: entries of the same voxel (one per frame that saw it) merged,
    voxels seen by ≥ min_views frames kept, mean position and colour. Returns (xyz, rgb, views)."""
    d = np.fromfile(path, np.dtype([("key", "<i8"), ("sx", "<f4", 3), ("sc", "<f4", 3), ("cnt", "<u4")]))
    if not len(d):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), np.zeros(0, np.int64)
    uk, inv = np.unique(d["key"], return_inverse=True)
    views = np.bincount(inv)
    keep = views >= min_views
    n = np.bincount(inv, d["cnt"])[keep]
    xyz = np.stack([np.bincount(inv, d["sx"][:, i])[keep] for i in range(3)], 1) / n[:, None]
    rgb = np.stack([np.bincount(inv, d["sc"][:, i])[keep] for i in range(3)], 1) / n[:, None]
    return xyz.astype(np.float32), rgb.round().clip(0, 255).astype(np.uint8), views[keep]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Lets one frame vote on every fused point: its prompted depth agrees with the point, sees past it (the point floats in space this frame sees as empty), or says nothing (the point is hidden or off-screen).
    """)


@app.function
def multiview_votes(pts: torch.Tensor, image, camera, depth: np.ndarray, agree: torch.Tensor, see: torch.Tensor,
                    tol: float, free: float, chunk: int = 1 << 23) -> None:
    """Adds one frame's votes to `agree` / `see` (int32 per point, on the GPU). A point projected into the frame
    agrees when the frame's depth at that pixel is within `tol` (relative) of the point's depth; the frame sees
    past it when even the nearest depth in the 3×3 pixels around is more than `free` (relative) farther, so a
    point on a foreground edge that lands next to the silhouette isn't voted out. Depth 0 = no data (mirrors).
    Undistorted (PINHOLE) cameras; the depth map may be at any resolution (scaled like the camera)."""
    h, w = depth.shape
    d = torch.from_numpy(depth).cuda()
    near = -torch.nn.functional.max_pool2d(-torch.where(d > 0, d, torch.inf)[None, None], 3, 1, 1)[0, 0]
    P = torch.from_numpy(image.cam_from_world().matrix()).to(pts)
    K = camera.calibration_matrix()
    fx, fy = K[0, 0] * w / camera.width, K[1, 1] * h / camera.height
    cx, cy = K[0, 2] * w / camera.width, K[1, 2] * h / camera.height
    for s in range(0, len(pts), chunk):
        pc = pts[s:s + chunk] @ P[:, :3].T + P[:, 3]
        z = pc[:, 2]
        u = fx * pc[:, 0] / z + cx
        v = fy * pc[:, 1] / z + cy
        idx = ((z > 1e-3) & (u >= 0) & (u < w) & (v >= 0) & (v < h)).nonzero().squeeze(1)
        z, ui, vi = z[idx], u[idx].long(), v[idx].long()
        dm, dn = d[vi, ui], near[vi, ui]
        agree.index_add_(0, idx + s, ((dm > 0) & ((z - dm).abs() < tol * dm)).int())
        see.index_add_(0, idx + s, (torch.isfinite(dn) & (z < dn * (1 - free))).int())


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Picks the frames for dense stereo: every N-th video frame plus all photos.
    """)


@app.function
def mvs_frame_names(rec, every: int) -> list[str]:
    """Frames used for dense stereo: every `every`-th frame of each video capture (neighbouring
    frames at 5 fps are nearly identical, so fewer reference frames lose little) and every photo
    (folders that notebook 01 names `photos_…`)."""
    by_folder = {}
    for i in rec.reg_image_ids():
        name = rec.image(i).name
        by_folder.setdefault(name.rsplit("/", 1)[0], []).append(name)
    names = []
    for folder, folder_names in sorted(by_folder.items()):
        folder_names.sort()
        names += folder_names if folder.rsplit("/", 1)[-1].startswith("photos_") else folder_names[::every]
    return names


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Builds a COLMAP MVS workspace for those frames (links, reduced model, configs).
    """)


@app.function
def make_mvs_workspace(ws: Path, dataset: Path, rec, names: list[str], sources: int) -> None:
    """COLMAP MVS workspace for a subset of frames (safe to call again when resuming).
    `images` links to the dataset's images; `sparse/` is the model with all other frames
    deregistered (their observations go too), so COLMAP's own `__auto__` source selection (most
    shared 3D points) only picks frames that also get a depth map; `stereo/` holds the configs.
    COLMAP aborts the whole process on a missing file, so everything it reads is created here."""
    keep = set(names)
    sub = pycolmap.Reconstruction(rec)
    for i in rec.reg_image_ids():
        if rec.image(i).name not in keep:
            sub.deregister_frame(rec.image(i).frame_id)
    (ws / "sparse").mkdir(parents=True, exist_ok=True)
    sub.write(ws / "sparse")
    if not (ws / "images").exists():
        (ws / "images").symlink_to(dataset.resolve() / "images")
    for d in ("depth_maps", "normal_maps", "consistency_graphs"):
        for n in names:
            (ws / "stereo" / d / n).parent.mkdir(parents=True, exist_ok=True)
    (ws / "stereo" / "patch-match.cfg").write_text("".join(f"{n}\n__auto__, {sources}\n" for n in names))
    (ws / "stereo" / "fusion.cfg").write_text("".join(f"{n}\n" for n in names))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Runs a long COLMAP call with a progress bar, its log saved to a file, and Stop support.
    """)


@app.function
def run_colmap(fn, log_path, title: str, total: int = 0, count=None) -> float:
    """Run a long COLMAP call `fn(token)` in a worker thread with its C++ log (glog → stderr)
    written to `log_path`. marimo's Stop cancels it through a pycolmap.CancellationToken (COLMAP
    finishes the image it is on; finished outputs stay). With `total` and `count()` (items done
    so far, polled every 2 s) it shows a progress bar, otherwise a spinner. Returns seconds."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    token, errors = pycolmap.CancellationToken(), []

    def work():
        try:
            fn(token)
        except Exception as e:  # re-raised below, in the cell
            errors.append(e)

    worker = threading.Thread(target=work, daemon=True)
    t0 = time.time()
    with open(log_path, "w", buffering=1) as log, wurlitzer.pipes(stdout=log, stderr=log):
        worker.start()
        try:
            if total:
                done = count()
                with mo.status.progress_bar(total=total, title=title, show_eta=True, show_rate=True) as bar:
                    bar.update(increment=done)  # already finished in an earlier, stopped run
                    while worker.is_alive():
                        worker.join(2)
                        now = count()
                        bar.update(increment=now - done)
                        done = now
            else:
                with mo.status.spinner(title=title):
                    while worker.is_alive():
                        worker.join(1)
        except KeyboardInterrupt:
            token.cancel()
            worker.join()
            raise
    if errors:
        raise errors[0]
    return time.time() - t0


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads a COLMAP dense depth map (`.bin`).
    """)


@app.function
def read_colmap_array(path) -> np.ndarray:
    """A COLMAP dense map (`stereo/depth_maps/*.bin`): text header `width&height&channels&`, then float32 in
    column-major order. Depth maps are in model units (metres here); 0 = no depth."""
    with open(path, "rb") as f:
        header = b""
        while header.count(b"&") < 3:
            header += f.read(1)
        w, h, c = map(int, header.split(b"&")[:3])
        data = np.fromfile(f, np.float32)
    return data.reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Averages a depth map with holes down to the prompt's resolution, using only the valid pixels.
    """)


@app.function
def average_down(depth: np.ndarray, size) -> np.ndarray:
    """A depth map (0 = hole) averaged down to `size` (w, h) over its valid pixels only. A cell needs
    ≥ 5 % valid pixels, else it stays a hole (0)."""
    valid = depth > 0
    num = cv2.resize(np.where(valid, depth, 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    den = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return np.where(den > 0.05, num / np.maximum(den, 1e-6), 0).astype(np.float32)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Renders the fused stereo cloud's depth from one frame's camera (a z-buffer on the GPU), so frames without their own PatchMatch depth map still get a measured prompt.
    """)


@app.function
def cloud_depth(xyz: torch.Tensor, image, camera, size, voxel: float, rmax: int = 4) -> np.ndarray:
    """Depth (metres, 0 = empty) of a point cloud (`xyz` on the GPU) seen from `image`, at `size` (w, h).
    A z-buffer keeps the nearest point per cell. Each point covers the cells its voxel spans at its depth
    (up to `rmax` each side), so near surfaces close up instead of letting points behind them show
    through the gaps; then a cell lying > 10 % behind the nearest of its 3×3 neighbours is dropped
    (background seen past the edge of a surface). Checked on Home against the frames' own PatchMatch
    maps: 0–2 % of cells > 10 % too far, against up to 38 % for a plain one-cell z-buffer.
    Undistorted (PINHOLE) cameras only."""
    w, h = size
    P = torch.from_numpy(image.cam_from_world().matrix()).to(xyz)
    K = camera.calibration_matrix()
    sx, sy = w / camera.width, h / camera.height
    pc = xyz @ P[:, :3].T + P[:, 3]
    z = pc[:, 2]
    u = (K[0, 0] * pc[:, 0] / z + K[0, 2]) * sx
    v = (K[1, 1] * pc[:, 1] / z + K[1, 2]) * sy
    ok = (z > 1e-3) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[ok].long(), v[ok].long(), z[ok]
    r = (0.5 * voxel * K[0, 0] * sx / z).long().clamp(0, rmax)  # footprint half-width in cells
    zbuf = torch.full((h * w,), float("inf"), device=xyz.device)
    for ri in range(int(r.max()) + 1 if len(r) else 0):
        m = r == ri
        um, vm, zm = u[m], v[m], z[m]
        for dy in range(-ri, ri + 1):
            for dx in range(-ri, ri + 1):
                uu, vv = um + dx, vm + dy
                k = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                zbuf.scatter_reduce_(0, vv[k] * w + uu[k], zm[k], "amin")
    d = zbuf.view(h, w).cpu().numpy()
    with np.errstate(over="ignore"):  # empty cells are inf
        front = d <= 1.1 * cv2.erode(d, np.ones((3, 3), np.uint8))
    return np.where(np.isfinite(d) & front, d, 0).astype(np.float32)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads COLMAP's record of which PatchMatch frames each fused stereo point came from (`<fused>.ply.vis`, written by stereo fusion).
    """)


@app.function
def fusion_visibility(vis_path, n_images: int) -> list:
    """Fused points per PatchMatch frame, from COLMAP's `<fused>.ply.vis`: a uint64 point count, then per point
    a uint32 count and the indices of the frames whose depth maps it was fused from. Index = position of the
    frame among the MVS workspace model's image ids in ascending order (checked on Home: 96–98 % of sampled
    points match the claimed frame's own depth map within 2 %). Returns frame index → point indices."""
    raw = np.fromfile(vis_path, np.uint32)
    n = int(raw[0]) | (int(raw[1]) << 32)
    starts = np.empty(n, np.int64)
    p = 2
    for i in range(n):  # each record starts with its own length, so this walk is sequential (≈ 5 s for 10 M points)
        starts[i] = p
        p += 1 + int(raw[p])
    is_count = np.zeros(len(raw), bool)
    is_count[:2] = True
    is_count[starts] = True
    img = raw[~is_count].astype(np.int32)
    pt = np.repeat(np.arange(n, dtype=np.int32), raw[starts].astype(np.int64))
    order = np.argsort(img, kind="stable")
    img, pt = img[order], pt[order]
    offs = np.searchsorted(img, np.arange(n_images + 1))
    return [pt[offs[j]:offs[j + 1]] for j in range(n_images)]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Counts the COLMAP points each frame shares with each PatchMatch frame: frames that share many see the same surfaces from the same side of a wall or floor.
    """)


@app.function
def covisibility(rec, names: list, ref_names: list) -> np.ndarray:
    """Shared SfM points between every frame in `names` (rows) and every frame in `ref_names` (columns), from
    the COLMAP model's tracks: the same criterion COLMAP uses to pick PatchMatch source views. Frames in another
    room or on another floor share (almost) none, so their stereo points stay out of this frame's prompt even
    where a blank wall or floor between them has no points to hide them."""
    import scipy.sparse as sp

    by = {rec.image(i).name: rec.image(i) for i in rec.reg_image_ids()}

    def incidence(nms):
        rows, cols = [], []
        for k, nm in enumerate(nms):
            pids = [p.point3D_id for p in by[nm].points2D if p.has_point3D()]
            rows += [k] * len(pids)
            cols += pids
        return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(nms), max(rec.point3D_ids()) + 1))

    return (incidence(names) @ incidence(ref_names).T).toarray()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Turns measured depth at prompt resolution (with holes) into a hole-free prompt for Prompt Depth Anything.
    """)


@app.function
def depth_prompt(measured: np.ndarray, disp: np.ndarray):
    """Prompt for Prompt Depth Anything from measured depth at prompt resolution (0 = hole; from
    `cloud_depth` and `average_down`): holes filled with Depth Anything V2 (`disp`, relative inverse depth)
    fitted to this frame's measured cells, everything clipped to their 1st–99th percentile. The model
    rescales its output to the prompt's min/max, so the prompt must have no holes or outliers (OpenCV's
    float inpainting invents values in big holes; nearest-value filling gave visibly worse depth in the
    test). Returns (prompt, measured share), or (None, share) when too little was measured to fit."""
    ok = measured > 0
    if ok.sum() < 30:
        return None, float(ok.mean())
    h, w = measured.shape
    lo, hi = np.percentile(measured[ok], [1, 99])
    d_low = cv2.resize(disp, (w, h), interpolation=cv2.INTER_AREA)
    filled = np.where(ok, measured, aligned_depth(d_low, fit_inverse_depth(d_low[ok], measured[ok])))
    filled = np.where(np.isfinite(filled), filled, hi)
    return np.clip(filled, lo, hi).astype(np.float32), float(ok.mean())


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Runs Prompt Depth Anything on one frame.
    """)


@app.function
def predict_prompted_depth(model_id: str, rgb: np.ndarray, prompt: np.ndarray) -> np.ndarray:
    """Prompt Depth Anything: metric depth (metres) at the network's resolution from a photo plus a coarse
    metric depth prompt. Weights are downloaded from Hugging Face on first use."""
    if model_id not in LOADED_MODELS:
        LOADED_MODELS[model_id] = (
            AutoImageProcessor.from_pretrained(model_id),
            AutoModelForDepthEstimation.from_pretrained(model_id).cuda().eval(),
        )
    processor, net = LOADED_MODELS[model_id]
    inputs = processor(images=Image.fromarray(rgb), prompt_depth=prompt, prompt_scale_to_meter=1.0,
                       return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = net(**inputs).predicted_depth
    return out[0].float().cpu().numpy()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Live preview for step 3: the photo with the stereo points it sees (real pixel positions), the filled prompt, and the generated depth, on one colour scale.
    """)


@app.function
def prompt_preview(rgb: np.ndarray, measured: np.ndarray, prompt: np.ndarray, depth: np.ndarray,
                   cloud: torch.Tensor, image, camera, width: int = 420, n_dots: int = 20000):
    """Three panels for one frame, all coloured with the same turbo scale (blue = near, the prompt's range):
    the faded photo with the fused stereo points this frame sees (at their real pixel positions: a point
    counts as seen when it lies within 3 % of the depth its prompt cell measured, so hidden points stay out
    as they do in the prompt; `n_dots` random ones drawn), the hole-free prompt the model gets, and Prompt
    Depth Anything's output. Images go out as JPEG to keep the live updates light."""
    lo, hi = float(prompt.min()), float(prompt.max())  # the prompt is clipped to the measured 1st–99th percentile
    turbo = lambda d: cv2.applyColorMap(np.clip((d - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8),
                                        cv2.COLORMAP_TURBO)  # BGR, for cv2 drawing and JPEG encoding
    h, w = rgb.shape[:2]
    size = (width, round(h * width / w))
    faded = (cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR) * 0.6 + 95).astype(np.uint8)
    # project the cloud (as in cloud_depth) and keep the points that agree with the measured prompt cell
    P = torch.from_numpy(image.cam_from_world().matrix()).to(cloud)
    K = camera.calibration_matrix()
    pc = cloud @ P[:, :3].T + P[:, 3]
    z = pc[:, 2]
    u = (K[0, 0] * pc[:, 0] / z + K[0, 2]) / camera.width   # 0–1 across the image
    v = (K[1, 1] * pc[:, 1] / z + K[1, 2]) / camera.height
    ok = (z > 1e-3) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    u, v, z = u[ok].cpu().numpy(), v[ok].cpu().numpy(), z[ok].cpu().numpy()
    mh, mw = measured.shape
    m = measured[(v * mh).astype(int), (u * mw).astype(int)]
    seen = np.nonzero((m > 0) & (z <= 1.03 * m))[0]
    pick = np.random.default_rng(0).choice(seen, min(n_dots, len(seen)), replace=False)
    cols = turbo(z[pick][None])[0]
    for x, y, c in zip((u[pick] * size[0]).astype(int), (v[pick] * size[1]).astype(int), cols):
        cv2.circle(faded, (int(x), int(y)), 1, tuple(int(c_) for c_ in c), -1)
    panels = [faded, cv2.resize(turbo(prompt), size, interpolation=cv2.INTER_NEAREST),
              cv2.resize(turbo(depth), size, interpolation=cv2.INTER_AREA)]
    captions = [f"photo + stereo points seen ({len(pick):,} of {len(seen):,} drawn); prompt {(measured > 0).mean():.0%} measured",
                f"prompt, holes filled by Depth Anything V2 ({lo:.2f}–{hi:.2f} m)",
                "Prompt Depth Anything output"]
    return mo.hstack([
        mo.vstack([mo.image(cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()), mo.md(f"<small>{c}</small>")])
        for p, c in zip(panels, captions)
    ], widths="equal", gap=0.5)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Which points lie inside the cut-out shapes. A shape is a box, an ellipsoid or a cylinder (axis = the shape's own z) with a position, rotation (`wxyz`) and full size along its own x, y, z in metres.
    """)


@app.function
def inside_cutouts(xyz: np.ndarray, shapes: list) -> np.ndarray:
    """True for points inside any of the shapes. Each point is moved into the shape's own frame and divided by
    the half-sizes, so every shape spans −1..1 on its axes."""
    hit = np.zeros(len(xyz), bool)
    for s in shapes:
        R = viser.transforms.SO3(np.asarray(s["wxyz"], float)).as_matrix()
        u = (np.asarray(xyz, np.float64) - s["position"]) @ R / (np.asarray(s["size"]) / 2)
        if s["kind"] == "box":
            hit |= (np.abs(u) <= 1).all(1)
        elif s["kind"] == "ellipsoid":
            hit |= (u**2).sum(1) <= 1
        else:  # cylinder
            hit |= ((u[:, :2] ** 2).sum(1) <= 1) & (np.abs(u[:, 2]) <= 1)
    return hit


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A cut-out shape as a closed mesh in world coordinates (trimesh's box, icosphere and cylinder, scaled and placed), for projecting it into the frames.
    """)


@app.function
def cutout_mesh(shape: dict) -> trimesh.Trimesh:
    if shape["kind"] == "box":
        m = trimesh.creation.box(extents=(2, 2, 2))
    elif shape["kind"] == "ellipsoid":
        m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    else:
        m = trimesh.creation.cylinder(radius=1.0, height=2.0, sections=48)
    T = np.eye(4)
    T[:3, :3] = viser.transforms.SO3(np.asarray(shape["wxyz"], float)).as_matrix() * (np.asarray(shape["size"]) / 2)
    T[:3, 3] = shape["position"]
    return m.apply_transform(T)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The 2D mask of one frame in COLMAP's mask format: 0 (black) where a cut-out shape covers the image, 255 elsewhere. Plain silhouettes: whatever sits in front of a shape in that view is masked too.
    """)


@app.function
def cutout_mask(meshes: list, image, camera, near: float = 1e-3) -> np.ndarray:
    """For an undistorted (pinhole) frame. The shapes are convex, so each outline is the convex hull of the
    projected vertices. A shape reaching behind the camera is first cut at `near` in front of it (trimesh's
    slice_plane); the cut edge then projects far out, so a camera inside a shape masks the whole frame."""
    mask = np.full((camera.height, camera.width), 255, np.uint8)
    P, K = image.cam_from_world().matrix(), camera.calibration_matrix()
    for m in meshes:
        v = m.vertices @ P[:, :3].T + P[:, 3]
        if (v[:, 2] <= near).all():
            continue
        if (v[:, 2] <= near).any():
            v = trimesh.Trimesh(v, m.faces, process=False).slice_plane([0, 0, near], [0, 0, 1]).vertices
        uv = (v @ K.T)[:, :2] / v[:, 2:] - 0.5  # COLMAP's pixel centres sit at +0.5
        hull = cv2.convexHull(np.clip(uv, -1e6, 1e6).astype(np.float32))
        cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 0)
    return mask


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The cut-out editor in the 3D viewer's side panel: add a box, ellipsoid or cylinder in front of the camera, click a shape to select it, drag the gizmo to move or rotate it, sliders for its size. Replaces an earlier editor (and its shapes) in the same viewer.
    """)


@app.function
def cutout_panel(viewer, shapes: list) -> dict:
    """Returns the editor state; `state["shapes"]` maps a name to its shape (kind, position, wxyz, size in m),
    `state["list"]()` gives them as a plain list. viser calls GUI callbacks synchronously and skips unchanged
    values, so `busy` is enough to keep the editor's own updates from feeding back."""
    viewer.gui.reset()
    viewer.scene.remove_by_name("/cutouts")
    viewer.scene.add_frame("/cutouts", show_axes=False)  # parent, so a new editor removes all shapes at once
    st = {"shapes": {}, "selected": None, "busy": False}
    gizmo = viewer.scene.add_transform_controls("/cutout_gizmo", scale=0.4, depth_test=False, visible=False)

    def draw(sid):
        s = st["shapes"][sid]
        kw = dict(color=(255, 150, 0) if sid == st["selected"] else (230, 40, 40), opacity=0.35, side="double",
                  wxyz=tuple(s["wxyz"]), position=tuple(s["position"]))
        name = f"/cutouts/{sid.replace(' ', '_')}"
        if s["kind"] == "box":
            h = viewer.scene.add_box(name, dimensions=tuple(s["size"]), **kw)
        elif s["kind"] == "ellipsoid":
            h = viewer.scene.add_icosphere(name, radius=0.5, scale=tuple(s["size"]), **kw)
        else:
            h = viewer.scene.add_cylinder(name, radius=0.5, height=1.0, scale=tuple(s["size"]), **kw)
        h.on_click(lambda _e: select(sid))

    with viewer.gui.add_folder("Cut-outs (moving objects)"):
        kind_in = viewer.gui.add_dropdown("Shape", ["ellipsoid", "cylinder", "box"])
        add_btn = viewer.gui.add_button("Add in front of the camera")
        copy_btn = viewer.gui.add_button("Copy selected")
        paste_btn = viewer.gui.add_button("Paste in front of the camera", disabled=True)
        sel_in = viewer.gui.add_dropdown("Selected", ["(none)"])
        size_in = [viewer.gui.add_slider(f"Size {a} (m)", 0.05, 6.0, 0.01, 1.0) for a in "xyz"]
        del_btn = viewer.gui.add_button("Delete selected", color="red")
        viewer.gui.add_markdown("Click a shape to select it, drag the gizmo to move or rotate it. Copy + Paste "
                                "makes a shape of the same kind, size and rotation in front of the camera. "
                                "Then press **Apply cut-outs** in the notebook.")

    def select(sid):
        prev, st["selected"] = st["selected"], sid
        for k in {prev, sid} - {None}:
            if k in st["shapes"]:
                draw(k)  # recolour: orange = selected
        st["busy"] = True
        try:
            sel_in.options = ["(none)", *st["shapes"]]
            sel_in.value = sid or "(none)"
            if sid:
                s = st["shapes"][sid]
                gizmo.position, gizmo.wxyz = tuple(s["position"]), tuple(s["wxyz"])
                for sl, v in zip(size_in, s["size"]):
                    sl.value = float(v)
            gizmo.visible = sid is not None
        finally:
            st["busy"] = False

    def add(kind, position, wxyz=(1.0, 0.0, 0.0, 0.0), size=(1.0, 1.0, 1.0)):
        n = 1 + max([int(k.split()[-1]) for k in st["shapes"]] or [0])
        sid = f"{kind} {n}"
        st["shapes"][sid] = dict(kind=kind, position=[float(x) for x in position], wxyz=[float(x) for x in wxyz],
                                 size=[float(x) for x in size])
        draw(sid)
        return sid

    def in_front(client):  # 1.5 m ahead of this tab's camera (viser cameras look along +z)
        cam = client.camera
        return np.asarray(cam.position) + 1.5 * viser.transforms.SO3(np.asarray(cam.wxyz)).as_matrix()[:, 2]

    @add_btn.on_click
    def _(e):
        select(add(kind_in.value, in_front(e.client)))  # upright

    @copy_btn.on_click
    def _(_e):
        if st["selected"]:
            st["clipboard"] = dict(st["shapes"][st["selected"]])
            paste_btn.disabled = False

    @paste_btn.on_click
    def _(e):
        s = st.get("clipboard")
        if s:
            select(add(s["kind"], in_front(e.client), s["wxyz"], s["size"]))

    @sel_in.on_update
    def _(_e):
        if not st["busy"]:
            select(None if sel_in.value == "(none)" else sel_in.value)

    @gizmo.on_update
    def _(_e):
        sid = st["selected"]
        if sid and not st["busy"]:
            st["shapes"][sid]["position"] = [float(x) for x in gizmo.position]
            st["shapes"][sid]["wxyz"] = [float(x) for x in gizmo.wxyz]
            draw(sid)

    def resize(k):
        def cb(_e):
            sid = st["selected"]
            if sid and not st["busy"]:
                st["shapes"][sid]["size"][k] = float(size_in[k].value)
                draw(sid)
        return cb

    for k, sl in enumerate(size_in):
        sl.on_update(resize(k))

    @del_btn.on_click
    def _(_e):
        sid = st["selected"]
        if sid:
            viewer.scene.remove_by_name(f"/cutouts/{sid.replace(' ', '_')}")
            del st["shapes"][sid]
            st["selected"] = None
            select(next(iter(st["shapes"]), None))

    for s in shapes:
        add(s["kind"], s["position"], s["wxyz"], s["size"])
    select(None)
    st["list"] = lambda: [dict(name=k) | v for k, v in st["shapes"].items()]
    return st


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads a frame's mirror mask (notebook 01, step 8b; COLMAP's format, black = mirror) at a given size: True where the pixel shows a mirror. None when the frame has no mask file (no mirror in view) or no mirror masks are chosen.
    """)


@app.function
def mirror_pixels(mirror_dir, name: str, size) -> np.ndarray | None:
    if mirror_dir is None or not (Path(mirror_dir) / f"{name}.png").exists():
        return None
    m = cv2.imread(str(Path(mirror_dir) / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, tuple(size), interpolation=cv2.INTER_AREA) < 128


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1 · Dataset
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Finds the undistorted datasets written by notebook 01 (step 10) and offers them in a dropdown, newest first.
    """)


@app.cell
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
    Loads the chosen dataset's COLMAP model: images, 3D points, and the overall scene size (used for voxel and point sizes).
    """)


@app.cell
def _(dataset_in):
    dataset = dataset_in.value
    scene_dir = dataset.parent.parent
    rec = pycolmap.Reconstruction(dataset / "sparse" / "0")
    image_ids = sorted(rec.reg_image_ids(), key=lambda i: rec.image(i).name)
    sparse_xyz = np.array([p.xyz for p in rec.points3D.values()], np.float32)
    sparse_rgb = np.array([p.color for p in rec.points3D.values()], np.uint8)
    _lo, _hi = np.percentile(sparse_xyz, [2, 98], axis=0)
    scene_size = float(np.linalg.norm(_hi - _lo))  # diagonal of the bulk of the scene, in model units
    # Lengths in this notebook are in mm, which assumes notebook 01 scaled the model to metres (ArUco step).
    _und = scene_dir / "runs" / "undistort.json"
    _und = json.loads(_und.read_text()) if _und.exists() else {}
    is_metric = _und.get("result", {}).get("undistorted_dir") == str(dataset) and _und.get("params", {}).get("scaled", False)
    _info = mo.md(
        f"**{len(image_ids)}** images, **{len(sparse_xyz):,}** COLMAP points, "
        f"cameras: {', '.join(f'`{c.model.name}` {c.width}×{c.height}' for c in rec.cameras.values())}, "
        f"scene size ≈ {scene_size:.2f} " + ("m (scaled to metres in notebook 01)." if is_metric else "model units.")
    )
    mo.vstack([_info] if is_metric else [_info, mo.callout(mo.md(
        "This dataset is not known to be scaled to metres (notebook 01, ArUco step), so the mm sizes below are "
        "really thousandths of a model unit."
    ), kind="warn")])
    return dataset, image_ids, rec, scene_dir, sparse_rgb, sparse_xyz


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Offers the mirror masks written by notebook 01 (step 8b → `<dataset>/masks/mirrors_<hash>/`), newest first. Chosen masks keep mirror pixels out of stereo fusion (COLMAP's own `mask_path`) and out of the prompted depth (prompts and fusion), so the reflected room doesn't become points behind the glass.
    """)


@app.cell
def _(dataset):
    _dirs = sorted((p.parent for p in (dataset / "masks").glob("mirrors_*/mirrors.json")),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    _opts = {"No mirror masks": None}
    for _p in _dirs:
        _m = json.loads((_p / "mirrors.json").read_text())
        _opts[f"{_p.name} ({len(_m['planes'])} mirrors, {len(_m['masked'])} frames)"] = _p
    mirror_in = mo.ui.dropdown(_opts, value=list(_opts)[min(1, len(_opts) - 1)],
                               label="Mirror masks (notebook 01, step 8b)")
    mirror_in if _dirs else mo.md("_No mirror masks for this dataset (notebook 01, step 8b): nothing is masked._")
    return (mirror_in,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The chosen mirror-mask folder (None = no masks), read in its own cell: marimo doesn't allow reading a dropdown's value in the cell that creates it.
    """)


@app.cell
def _(mirror_in):
    mirror_dir = mirror_in.value
    return (mirror_dir,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Controls for step 2: which frames, how many source views, image size, and the **Run PatchMatch** button.
    """)


@app.cell
def _(scene_dir):
    _s = load_settings(scene_dir, "mvs")
    mvs_every_in = mo.ui.slider(1, 20, value=_s.get("every", 3), show_value=True,
                                label="Use every N-th video frame (photos: all)")
    mvs_sources_in = mo.ui.slider(4, 20, value=_s.get("sources", 10), show_value=True, label="Source views per frame")
    mvs_size_in = mo.ui.dropdown(["600", "800", "1200", "1600"], value=str(_s.get("max_size", 800)),
                                 label="Max image size (px, long side)")
    stereo_btn = mo.ui.run_button(label="Run PatchMatch")
    mo.vstack([
        mo.md(
            "## 2 · COLMAP dense stereo (PatchMatch)\n"
            "Depth from *matching between real views* instead of one image at a "
            "time, so object edges stay sharp and nothing gets averaged between frames. A photometric pass, then a "
            "geometric pass that keeps only depths the neighbouring views agree with. It leaves blank walls empty "
            "(nothing to match), which is where step 3 helps.  \n"
            "The time estimate below updates with the settings: seconds per frame from this scene's last PatchMatch "
            "run (≈ 8 s at 800 px and 10 sources before the first one), × (size / 800)² × (sources / 10). "
            "**Stop** is safe: finished depth maps are kept and the next run continues from there."
        ),
        mvs_every_in, mvs_sources_in, mvs_size_in, stereo_btn,
    ])
    return mvs_every_in, mvs_size_in, mvs_sources_in, stereo_btn


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Builds the workspace (folder named after the settings) and runs PatchMatch; resumes where a stopped run left off.
    """)


@app.cell
def _(
    dataset,
    mvs_every_in,
    mvs_size_in,
    mvs_sources_in,
    rec,
    scene_dir,
    stereo_btn,
):
    mvs_cfg = dict(every=mvs_every_in.value, sources=mvs_sources_in.value, max_size=int(mvs_size_in.value))
    save_settings(scene_dir, "mvs", load_settings(scene_dir, "mvs") | mvs_cfg)
    mvs_ws = dataset / "mvs" / f"pm_{short_hash(mvs_cfg)}"
    mvs_names = mvs_frame_names(rec, mvs_cfg["every"])
    _depth_dir = mvs_ws / "stereo" / "depth_maps"
    _n_maps = lambda: sum(1 for _ in _depth_dir.rglob("*.bin")) if _depth_dir.exists() else 0  # photometric + geometric
    _n_geo = lambda: sum(1 for _ in _depth_dir.rglob("*.geometric.bin")) if _depth_dir.exists() else 0

    _done_flag = mvs_ws / "patch_match.done"  # COLMAP skips frames without source views, so counting maps is not enough
    if stereo_btn.value and not _done_flag.exists():
        _before = _n_geo()
        make_mvs_workspace(mvs_ws, dataset, rec, mvs_names, mvs_cfg["sources"])
        _opts = pycolmap.PatchMatchOptions()
        _opts.max_image_size = mvs_cfg["max_size"]
        _opts.cache_size = 8  # GB of images/maps kept in RAM (default 32 > this machine)
        _secs = run_colmap(
            lambda tok: pycolmap.patch_match_stereo(mvs_ws, options=_opts, cancellation_token=tok),
            mvs_ws / "logs" / "patch_match.log", "PatchMatch: photometric pass, then geometric pass",
            total=2 * len(mvs_names), count=_n_maps,
        )
        log_step(scene_dir, "mvs_stereo", mvs_cfg | dict(dataset=str(dataset)),
                 dict(workspace=str(mvs_ws), frames=len(mvs_names), frames_run=len(mvs_names) - _before,
                      depth_maps=_n_geo(), seconds=round(_secs, 1)))
        _done_flag.touch()  # only reached when the run was not stopped

    mvs_ready = _done_flag.exists()
    # Time estimate: seconds per frame (both passes) normalised to 800 px and 10 sources, from this scene's last
    # PatchMatch run (a resumed run only counts the frames it computed), else ≈ 8 s measured on the 4070 SUPER.
    # Cost grows with the pixels, (size / 800)², and with the number of source views.
    _scale = lambda p: (p["max_size"] / 800) ** 2 * p["sources"] / 10
    _hist = scene_dir / "runs" / "history.jsonl"
    _runs = [r for r in map(json.loads, _hist.read_text().splitlines()) if r["step"] == "mvs_stereo"
             and r["result"].get("seconds")] if _hist.exists() else []
    _unit, _from = 8.0, "default for this GPU"
    if _runs:
        _r = _runs[-1]
        _unit = _r["result"]["seconds"] / max(1, _r["result"].get("frames_run", _r["result"]["frames"])) / _scale(_r["params"])
        _from = f"measured in the run of {_r['time']}"
    _per_frame = _unit * _scale(mvs_cfg)
    _left = len(mvs_names) - _n_geo()
    _est = _left * _per_frame
    mo.callout(mo.md(
        f"Depth maps for **{_n_geo()} / {len(mvs_names)}** frames in `{mvs_ws}` (COLMAP skips frames with no usable source view)." if mvs_ready else
        f"{_n_geo()} / {len(mvs_names)} frames have a depth map. Estimated time for the {_left} left: "
        f"**≈ {_est:,.0f} s** ({_est / 60:.0f} min; {_per_frame:.1f} s per frame, {_from}) → "
        f"press **Run PatchMatch**. Log: `{mvs_ws / 'logs' / 'patch_match.log'}`"
    ), kind="success" if mvs_ready else "info")
    return mvs_cfg, mvs_ready, mvs_ws


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Controls for stereo fusion and the **Fuse stereo points** button.
    """)


@app.cell
def _(scene_dir):
    _s = load_settings(scene_dir, "mvs")
    mvs_views_in = mo.ui.slider(2, 10, value=_s.get("min_views", 5), show_value=True, label="Min views per point")
    mvs_voxel_in = mo.ui.slider(2, 50, step=1, value=_s.get("voxel_mm", 10), show_value=True,
                                label="Thin to voxel (mm)")
    mvs_fuse_btn = mo.ui.run_button(label="Fuse stereo points")
    mo.vstack([
        mo.md(
            "### Stereo fusion\n"
            "COLMAP merges the depth maps into points, keeping a pixel only where enough views agree (reprojection "
            "< 2 px, depth within 1 %). The result is thinned to one point per voxel for gsplat."
        ),
        mvs_views_in, mvs_voxel_in, mvs_fuse_btn,
    ])
    return mvs_fuse_btn, mvs_views_in, mvs_voxel_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Fuses the depth maps with COLMAP, thins the points to a voxel grid, and writes `mvs_points.npz` + `init_points.ply` (stereo points + COLMAP points).
    """)


@app.cell
def _(
    dataset,
    mirror_dir,
    mvs_cfg,
    mvs_fuse_btn,
    mvs_ready,
    mvs_views_in,
    mvs_voxel_in,
    mvs_ws,
    scene_dir,
    sparse_rgb,
    sparse_xyz,
):
    _fuse_cfg = dict(min_views=mvs_views_in.value) | (dict(mirrors=mirror_dir.name) if mirror_dir else {})  # only when set: older fusions keep their files
    mvs_fuse_cfg = _fuse_cfg | dict(voxel_mm=mvs_voxel_in.value)
    save_settings(scene_dir, "mvs", load_settings(scene_dir, "mvs") | mvs_fuse_cfg)
    _fused = mvs_ws / f"fused_{short_hash(_fuse_cfg)}.ply"
    mvs_fused = _fused  # raw fused points + COLMAP's `.vis` (which frames measured each point), for step 3
    mvs_points_dir = mvs_ws / f"points_{short_hash(mvs_fuse_cfg)}"
    _voxel = mvs_voxel_in.value / 1000  # mm → model units (metres)

    if mvs_ready and mvs_fuse_btn.value and not (mvs_points_dir / "mvs_points.npz").exists():
        _t0 = time.time()
        if not _fused.exists():
            _opts = pycolmap.StereoFusionOptions()
            _opts.min_num_pixels = mvs_views_in.value
            _opts.max_image_size = mvs_cfg["max_size"]  # same size as the depth maps
            _opts.cache_size = 8
            if mirror_dir:  # COLMAP skips the black pixels of <mask_path>/<image>.png (rescaled to the depth map)
                _opts.mask_path = str(mirror_dir)
            run_colmap(
                lambda tok: pycolmap.stereo_fusion(_fused, mvs_ws, input_type="geometric", options=_opts,
                                                   output_type="ply", cancellation_token=tok),
                mvs_ws / "logs" / f"fusion_{_fused.stem}.log", "Stereo fusion",
            )
        _pc = trimesh.load(_fused)
        _raw = len(_pc.vertices)
        _key, _sx, _sc, _cnt = per_frame_voxels(np.asarray(_pc.vertices), np.asarray(_pc.colors)[:, :3], _voxel)
        _xyz = (_sx / _cnt[:, None]).astype(np.float32)
        _rgb = (_sc / _cnt[:, None]).round().astype(np.uint8)
        mvs_points_dir.mkdir(parents=True, exist_ok=True)
        np.savez(mvs_points_dir / "mvs_points.npz", xyz=_xyz, rgb=_rgb)
        _all_xyz = np.concatenate([sparse_xyz, _xyz])
        _all_rgb = np.concatenate([sparse_rgb, _rgb])
        trimesh.PointCloud(_all_xyz, colors=np.column_stack([_all_rgb, np.full(len(_all_rgb), 255, np.uint8)])
                           ).export(mvs_points_dir / "init_points.ply")
        log_step(scene_dir, "mvs_fuse", mvs_cfg | mvs_fuse_cfg | dict(dataset=str(dataset)), dict(
            points_dir=str(mvs_points_dir), fused_points=_raw, mvs_points=len(_xyz),
            sparse_points=len(sparse_xyz), voxel=_voxel, seconds=round(time.time() - _t0, 1),
        ))

    if (mvs_points_dir / "mvs_points.npz").exists():
        _d = np.load(mvs_points_dir / "mvs_points.npz")
        mvs_xyz, mvs_rgb = _d["xyz"], _d["rgb"]
        _msg = mo.callout(mo.md(
            f"**{len(mvs_xyz):,}** stereo points (+ {len(sparse_xyz):,} COLMAP points) → "
            f"`{mvs_points_dir / 'init_points.ply'}`  \nVoxel {mvs_voxel_in.value} mm."
        ), kind="success")
    else:  # empty layer, so the 3D view below still works without stereo points
        mvs_xyz, mvs_rgb = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        _msg = mo.callout(mo.md(
            "Run PatchMatch first." if not mvs_ready else "Not fused with these settings yet → press **Fuse stereo points**."
        ), kind="info")
    _msg
    return mvs_fuse_cfg, mvs_fused, mvs_points_dir, mvs_rgb, mvs_xyz


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Controls for step 3: model, which frames, and the **Predict prompted depth** button.
    """)


@app.cell
def _(scene_dir):
    _s = load_settings(scene_dir, "prompt_depth")
    PROMPT_MODELS = {
        "Prompt Depth Anything Large": "depth-anything/prompt-depth-anything-vitl-hf",
        "Prompt Depth Anything Small": "depth-anything/prompt-depth-anything-vits-hf",
    }
    prompt_model_in = mo.ui.dropdown(list(PROMPT_MODELS), value=_s.get("model", "Prompt Depth Anything Large"), label="Model")
    prompt_every_in = mo.ui.slider(1, 20, value=_s.get("every", 1), show_value=True,
                                   label="Every N-th video frame (1 = all; photos always)")
    prompt_covis_in = mo.ui.slider(5, 60, step=5, value=_s.get("covisible", 20), show_value=True,
                                    label="Stereo points from the N PatchMatch frames sharing the most SfM points")
    prompt_btn = mo.ui.run_button(label="Predict prompted depth")
    mo.vstack([
        mo.md(
            "## 3 · Prompt Depth Anything (PatchMatch as the prompt)\n"
            "PatchMatch's depth (measured, sharp, but with holes on blank surfaces) is the *prompt* for Prompt Depth "
            "Anything, which returns full metric depth that agrees with it. A frame's prompt is step 2's fused stereo "
            "points seen from that frame (a z-buffer) plus the frame's own PatchMatch depth map where it has one, so "
            "every frame gets a measured prompt, not only the PatchMatch frames. Only points measured by the N PatchMatch "
            "frames that share the most COLMAP points with this frame are used (COLMAP records which frames each fused "
            "point came from): a z-buffer can't hide what's behind a blank wall or floor that has no points, so without "
            "this, the floor below and the next room showed through (on Home: cells > 50 % too far 0.7 % → 0.08 %, "
            "worst frame 5.2 % → 0.7 %, for 49 % instead of 58 % measured). "
            "What's still missing (blank walls) is filled with Depth Anything V2 fitted to the measured part. On Home "
            "49–91 % of each prompt was measured this way (30–75 % from a frame's own map alone). Earlier test: "
            "neighbouring frames disagreed by 3–7 % instead of 12–22 % with Depth Anything V2 alone. "
            "≈ 0.5–1 s per frame."
        ),
        mo.hstack([prompt_model_in, prompt_every_in, prompt_covis_in], justify="start", gap=2),
        prompt_btn,
    ])
    return (
        PROMPT_MODELS,
        prompt_btn,
        prompt_covis_in,
        prompt_every_in,
        prompt_model_in,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Builds each frame's prompt (z-buffer of the stereo points its most covisible PatchMatch frames measured + its own PatchMatch depth, holes filled by Depth Anything V2) and predicts metric depth, showing the latest frame live (photo + prompt dots, prompt, result); resumes where a stopped run left off.
    """)


@app.cell(hide_code=True, expand_output=True)
def _(
    PROMPT_MODELS,
    dataset,
    image_ids,
    mirror_dir,
    mvs_fuse_cfg,
    mvs_fused,
    mvs_points_dir,
    mvs_ws,
    mvs_xyz,
    prompt_btn,
    prompt_covis_in,
    prompt_every_in,
    prompt_model_in,
    rec,
    scene_dir,
):
    prompt_model_id = PROMPT_MODELS[prompt_model_in.value]
    _fill_id = DEPTH_MODELS["Depth Anything V2 Large"]  # fills the prompt's holes, fitted per frame
    prompt_cfg = dict(model=prompt_model_id, cloud=mvs_points_dir.name, fill=_fill_id,
                      covisible=prompt_covis_in.value) | (
        dict(mirrors=mirror_dir.name) if mirror_dir else {})
    prompt_dir = mvs_ws / f"prompt_{prompt_model_id.split('/')[-1]}_{short_hash(prompt_cfg)}"
    prompt_path = lambda name: prompt_dir / f"{name}.npy"
    _raw = lambda name: dataset / "depth_prior" / f"raw_{_fill_id.split('/')[-1]}" / f"{name}.npy"  # cached Depth Anything V2
    _geo = lambda name: mvs_ws / "stereo" / "depth_maps" / f"{name}.geometric.bin"
    prompt_frames = mvs_frame_names(rec, prompt_every_in.value)
    _skip_file = prompt_dir / "skipped.json"  # frames with too little measured depth to build a prompt
    _skipped = set(json.loads(_skip_file.read_text())) if _skip_file.exists() else set()
    _missing = lambda: [n for n in prompt_frames if n not in _skipped and not prompt_path(n).exists()]
    _cloud_ready = len(mvs_xyz) > 0 and Path(f"{mvs_fused}.vis").exists()

    if _cloud_ready and prompt_btn.value and _missing():
        save_settings(scene_dir, "prompt_depth", load_settings(scene_dir, "prompt_depth") | dict(
            model=prompt_model_in.value, every=prompt_every_in.value, covisible=prompt_covis_in.value))
        _by_name = {rec.image(i).name: rec.image(i) for i in image_ids}
        _todo = _missing()
        with mo.status.spinner(title="Reading which frames measured each stereo point, and the frames' shared SfM points (≈ 30 s)"):
            _ws_rec = pycolmap.Reconstruction(mvs_ws / "sparse")  # the PatchMatch frames, in the .vis file's order
            _pm_names = [_ws_rec.image(i).name for i in sorted(_ws_rec.reg_image_ids())]
            _seen_by = fusion_visibility(f"{mvs_fused}.vis", len(_pm_names))
            _covis = covisibility(rec, _todo, _pm_names)
            _row = {n: k for k, n in enumerate(_todo)}
            _cloud = torch.from_numpy(np.asarray(trimesh.load(mvs_fused).vertices, np.float32)).cuda()  # raw, not voxelized
        _voxel = mvs_fuse_cfg["voxel_mm"] / 1000  # mm → metres
        _t0, _cov, _shown = time.time(), [], 0.0
        for _name in mo.status.progress_bar(_todo, title=f"{prompt_model_in.value}", show_eta=True, show_rate=True):
            _im = _by_name[_name]
            _cam = rec.camera(_im.camera_id)
            _sc = 256 / max(_cam.width, _cam.height)  # LiDAR-like prompt resolution
            _size = (round(_cam.width * _sc), round(_cam.height * _sc))
            _top = np.argsort(-_covis[_row[_name]])[: prompt_covis_in.value]  # includes the frame itself if it is one
            _sel = [_seen_by[j] for j in _top if _covis[_row[_name], j] > 0]
            _pts = _cloud[torch.from_numpy(np.unique(np.concatenate(_sel)) if _sel else np.zeros(0, np.int64)).cuda().long()]
            _measured = cloud_depth(_pts, _im, _cam, _size, _voxel)
            if _geo(_name).exists():  # the frame's own PatchMatch depth wins where it has some
                _own = average_down(read_colmap_array(_geo(_name)), _size)
                _measured = np.where(_own > 0, _own, _measured)
            _mirror = mirror_pixels(mirror_dir, _name, _size)
            if _mirror is not None:  # no measured depth from reflections: Depth Anything fills those pixels
                _measured = np.where(_mirror, 0, _measured)
            _rgb = read_rgb(dataset / "images" / _name)
            if _raw(_name).exists():
                _disp = np.load(_raw(_name)).astype(np.float32)
            else:
                _disp = predict_disparity(_fill_id, _rgb)
                _raw(_name).parent.mkdir(parents=True, exist_ok=True)
                np.save(_raw(_name), _disp.astype(np.float16))
            _prompt, _c = depth_prompt(_measured, _disp)
            _cov.append(_c)
            if _prompt is None:
                _skipped.add(_name)
                continue
            _d = predict_prompted_depth(prompt_model_id, _rgb, _prompt)
            prompt_path(_name).parent.mkdir(parents=True, exist_ok=True)
            np.save(prompt_path(_name), _d.astype(np.float16))
            if time.time() - _shown > 3.0:  # live preview under the progress bar, every 3 s (≈ 0.3 s to draw)
                _panel = mo.vstack([
                    mo.md(f"`{_name}`: " + ("own PatchMatch map + " if _geo(_name).exists() else "") + f"stereo points of the {prompt_covis_in.value} most covisible PatchMatch frames"),
                    prompt_preview(_rgb, _measured, _prompt, _d, _pts, _im, _cam),
                ])
                if _shown == 0.0:
                    mo.output.append(_panel)
                else:
                    mo.output.replace_at_index(_panel, 1)  # index 0 is the progress bar
                _shown = time.time()
        del _cloud, _pts, _seen_by, _covis
        torch.cuda.empty_cache()
        prompt_dir.mkdir(parents=True, exist_ok=True)
        _skip_file.write_text(json.dumps(sorted(_skipped)))
        log_step(scene_dir, "prompt_depth", prompt_cfg | dict(workspace=str(mvs_ws), every=prompt_every_in.value), dict(
            prompt_dir=str(prompt_dir), frames=len(_todo), skipped=len(_skipped),
            median_measured_share=round(float(np.median(_cov)), 3) if _cov else None,
            seconds=round(time.time() - _t0, 1),
        ))

    prompt_names = [n for n in prompt_frames if prompt_path(n).exists()]
    prompt_ready = bool(prompt_names) and not _missing()
    mo.callout(mo.md(
        f"Prompted depth for **{len(prompt_names)} / {len(prompt_frames)}** frames in `{prompt_dir}`"
        + (f" ({len(_skipped)} skipped: too little measured depth)." if _skipped else ".")
        if prompt_ready else
        "Fuse the stereo points (step 2) first: the prompts come from that cloud." if not _cloud_ready else
        f"{len(prompt_names)} / {len(prompt_frames)} frames done → press **Predict prompted depth**."
    ), kind="success" if prompt_ready else "info")
    return prompt_dir, prompt_model_id, prompt_names, prompt_path, prompt_ready


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Controls for fusing the prompted depth and the **Fuse prompted depth** button.
    """)


@app.cell
def _(scene_dir):
    _s = load_settings(scene_dir, "prompt_depth")
    prompt_stride_in = mo.ui.slider(1, 16, step=1, value=_s.get("stride", 4), show_value=True,
                                    label="Sample every N network pixels")
    prompt_edge_in = mo.ui.slider(0.01, 0.3, step=0.01, value=_s.get("edge", 0.05), show_value=True,
                                  label="Depth-edge cut-off (|∇ log depth| per pixel)")
    prompt_voxel_in = mo.ui.slider(2, 50, step=1, value=_s.get("voxel_mm", 10), show_value=True, label="Voxel size (mm)")
    prompt_views_in = mo.ui.slider(1, 15, step=1, value=_s.get("min_views", 3), show_value=True,
                                   label="Keep voxels seen by at least N frames")
    prompt_fuse_btn = mo.ui.run_button(label="Fuse prompted depth")
    mo.vstack([
        mo.md(
            "### Fuse prompted depth\n"
            "Depth → 3D via the COLMAP poses, depth edges dropped, one point per voxel, "
            "voxels seen by too few frames dropped."
        ),
        prompt_stride_in, prompt_edge_in, prompt_voxel_in, prompt_views_in, prompt_fuse_btn,
    ])
    return (
        prompt_edge_in,
        prompt_fuse_btn,
        prompt_stride_in,
        prompt_views_in,
        prompt_voxel_in,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Back-projects all prompted depth maps, fuses them on the voxel grid (voxels spilled to 32 bucket files on disk, then merged one bucket at a time, so memory stays bounded), and writes `prompt_points.npz` + `init_points.ply` (prompted-depth points + COLMAP points).
    """)


@app.cell
def _(
    dataset,
    image_ids,
    mirror_dir,
    mvs_ws,
    prompt_dir,
    prompt_edge_in,
    prompt_fuse_btn,
    prompt_model_id,
    prompt_names,
    prompt_path,
    prompt_ready,
    prompt_stride_in,
    prompt_views_in,
    prompt_voxel_in,
    rec,
    scene_dir,
    sparse_rgb,
    sparse_xyz,
):
    prompt_fuse_cfg = dict(model=prompt_model_id, workspace=mvs_ws.name, stride=prompt_stride_in.value,
                           edge=prompt_edge_in.value, voxel_mm=prompt_voxel_in.value, min_views=prompt_views_in.value
                           ) | (dict(mirrors=mirror_dir.name) if mirror_dir else {})
    save_settings(scene_dir, "prompt_depth", load_settings(scene_dir, "prompt_depth") | {
        k: v for k, v in prompt_fuse_cfg.items() if k not in ("model", "workspace", "mirrors")})
    prompt_points_dir = prompt_dir / f"points_{short_hash(prompt_fuse_cfg)}"
    _voxel = prompt_voxel_in.value / 1000  # mm → model units (metres)

    if prompt_ready and prompt_fuse_btn.value and not (prompt_points_dir / "prompt_points.npz").exists():
        import shutil as _shutil
        _t0, _entries = time.time(), 0
        _spill = prompt_points_dir / "spill"  # temporary voxel buckets (36 bytes per voxel per frame), removed below
        _shutil.rmtree(_spill, ignore_errors=True)  # leftovers of a stopped run
        _spill.mkdir(parents=True)
        _files = [open(_spill / f"{_b:02d}.bin", "wb") for _b in range(32)]
        _by_name = {rec.image(i).name: i for i in image_ids}
        try:
            for _name in mo.status.progress_bar(prompt_names, title="Back-projecting prompted depth", show_eta=True):
                _im = rec.image(_by_name[_name])
                _depth = np.load(prompt_path(_name)).astype(np.float32)
                _mirror = mirror_pixels(mirror_dir, _name, _depth.shape[::-1])
                if _mirror is not None:
                    _depth[_mirror] = 0  # mirror pixels: no points (backproject drops depth ≤ 0)
                _xyz, _rgb = backproject(
                    _im, rec.camera(_im.camera_id), _depth,
                    read_rgb(dataset / "images" / _name), prompt_stride_in.value, prompt_edge_in.value, np.inf,
                )
                if len(_xyz):
                    _entries += spill_voxels(_files, *per_frame_voxels(_xyz, _rgb, _voxel))
        finally:
            for _f in _files:
                _f.close()
        _out = [fuse_bucket(_p, prompt_views_in.value)  # one bucket in memory at a time
                for _p in mo.status.progress_bar(sorted(_spill.glob("*.bin")), title="Fusing voxel buckets")]
        _xyz = np.concatenate([_o[0] for _o in _out])
        _rgb = np.concatenate([_o[1] for _o in _out])
        _views = np.concatenate([_o[2] for _o in _out])
        _shutil.rmtree(_spill)
        prompt_points_dir.mkdir(parents=True, exist_ok=True)
        np.savez(prompt_points_dir / "prompt_points.npz", xyz=_xyz, rgb=_rgb, views=_views)
        _all_xyz = np.concatenate([sparse_xyz, _xyz])
        _all_rgb = np.concatenate([sparse_rgb, _rgb])
        trimesh.PointCloud(_all_xyz, colors=np.column_stack([_all_rgb, np.full(len(_all_rgb), 255, np.uint8)])
                           ).export(prompt_points_dir / "init_points.ply")
        log_step(scene_dir, "prompt_fuse", prompt_fuse_cfg | dict(dataset=str(dataset)), dict(
            points_dir=str(prompt_points_dir), frames=len(prompt_names), prompt_points=len(_xyz),
            sparse_points=len(sparse_xyz), voxel_entries=_entries, seconds=round(time.time() - _t0, 1),
        ))

    if (prompt_points_dir / "prompt_points.npz").exists():
        _d = np.load(prompt_points_dir / "prompt_points.npz")
        prompt_xyz, prompt_rgb = _d["xyz"], _d["rgb"]
        _msg = mo.callout(mo.md(
            f"**{len(prompt_xyz):,}** prompted-depth points (+ {len(sparse_xyz):,} COLMAP points) → "
            f"`{prompt_points_dir / 'init_points.ply'}`  \nVoxel {prompt_voxel_in.value} mm; median views per voxel "
            f"{int(np.median(_d['views']))}."
        ), kind="success")
    else:  # empty layer, so the 3D view below still works
        prompt_xyz, prompt_rgb = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        _msg = mo.callout(mo.md(
            "Predict prompted depth first." if not prompt_ready else "Not fused with these settings yet → press **Fuse prompted depth**."
        ), kind="info")
    _msg
    return prompt_points_dir, prompt_rgb, prompt_xyz


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Controls for the multi-view check: when a frame agrees with a point or sees past it, and which points to keep.
    """)


@app.cell(hide_code=True)
def _(scene_dir):
    _s = load_settings(scene_dir, "prompt_check")
    prompt_tol_in = mo.ui.slider(1, 20, value=_s.get("tol_pct", 5), show_value=True,
                                 label="A frame agrees if its depth there is within (%)")
    prompt_free_in = mo.ui.slider(2, 50, value=_s.get("free_pct", 10), show_value=True,
                                  label="A frame sees past it if its depth there is farther by more than (%)")
    prompt_agree_in = mo.ui.slider(1, 30, value=_s.get("min_agree", 3), show_value=True,
                                   label="Keep points at least N frames agree with")
    prompt_seeshare_in = mo.ui.slider(0, 100, step=5, value=_s.get("max_see_pct", 20), show_value=True,
                                      label="… and at most this share of the votes sees past (%)")
    prompt_check_btn = mo.ui.run_button(label="Check prompted points")
    mo.vstack([
        mo.md(
            "### Multi-view check\n"
            "Voxel counting keeps a point once a few frames put something there, even when other frames look straight "
            "through that spot. Where stereo found little (dark, uniform corridors) the prompted depth is mostly a guess "
            "that differs per frame, and those guesses survive as floaters. Here every frame votes on every fused point: "
            "its prompted depth **agrees** with the point, **sees past** it (the point floats in space this frame sees as "
            "empty), or says nothing (hidden or off-screen). On Home (2.9 M points at 30 mm, 7005 frames) the votes take "
            "≈ 50 s and the defaults keep ≈ 46 %: crisp walls stay, the fuzzy shells beside them and the scatter inside "
            "rooms go; dim walls where frames disagree lose points too. The votes are saved, so the two *keep* sliders "
            "apply instantly. The result is its own cloud (*Prompted, multi-view checked*) in the 3D view and the export."
        ),
        prompt_tol_in, prompt_free_in, prompt_check_btn, prompt_agree_in, prompt_seeshare_in,
    ])
    return (
        prompt_agree_in,
        prompt_check_btn,
        prompt_free_in,
        prompt_seeshare_in,
        prompt_tol_in,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Collects every frame's votes on the fused prompted points (once per points folder and tolerance setting, saved as `votes_<hash>.npz`), then keeps the points enough frames agree with and few see past.
    """)


@app.cell(hide_code=True)
def _(
    image_ids,
    mirror_dir,
    prompt_agree_in,
    prompt_check_btn,
    prompt_free_in,
    prompt_names,
    prompt_path,
    prompt_points_dir,
    prompt_rgb,
    prompt_seeshare_in,
    prompt_tol_in,
    prompt_xyz,
    rec,
    scene_dir,
):
    save_settings(scene_dir, "prompt_check", dict(tol_pct=prompt_tol_in.value, free_pct=prompt_free_in.value,
                                                  min_agree=prompt_agree_in.value, max_see_pct=prompt_seeshare_in.value))
    _check_cfg = dict(tol=prompt_tol_in.value / 100, free=prompt_free_in.value / 100) | (
        dict(mirrors=mirror_dir.name) if mirror_dir else {})
    _votes_path = prompt_points_dir / f"votes_{short_hash(_check_cfg)}.npz"

    if prompt_check_btn.value and len(prompt_xyz) and not _votes_path.exists():
        _t0 = time.time()
        _by_name = {rec.image(i).name: rec.image(i) for i in image_ids}
        _pts = torch.from_numpy(prompt_xyz).cuda()
        _agree = torch.zeros(len(_pts), dtype=torch.int32, device="cuda")
        _see = torch.zeros_like(_agree)
        for _name in mo.status.progress_bar(prompt_names, title="Every frame votes on every point", show_eta=True):
            _im = _by_name[_name]
            _depth = np.load(prompt_path(_name)).astype(np.float32)
            _mirror = mirror_pixels(mirror_dir, _name, _depth.shape[::-1])
            if _mirror is not None:
                _depth[_mirror] = 0  # no votes from reflections
            multiview_votes(_pts, _im, rec.camera(_im.camera_id), _depth, _agree, _see,
                            _check_cfg["tol"], _check_cfg["free"])
        np.savez(_votes_path, agree=_agree.cpu().numpy(), see=_see.cpu().numpy())
        del _pts, _agree, _see
        torch.cuda.empty_cache()
        log_step(scene_dir, "prompt_check", _check_cfg | dict(points_dir=str(prompt_points_dir)), dict(
            votes=str(_votes_path), frames=len(prompt_names), points=len(prompt_xyz), seconds=round(time.time() - _t0, 1)))

    _votes = np.load(_votes_path) if _votes_path.exists() and len(prompt_xyz) else None
    if _votes is not None and len(_votes["agree"]) == len(prompt_xyz):
        _a, _sp = _votes["agree"], _votes["see"]
        _keep = (_a >= prompt_agree_in.value) & (_sp <= prompt_seeshare_in.value / 100 * (_a + _sp))
        checked_xyz, checked_rgb = prompt_xyz[_keep], prompt_rgb[_keep]
        _msg = mo.callout(mo.md(
            f"Kept **{_keep.sum():,}** of {len(prompt_xyz):,} prompted points ({_keep.mean():.0%}). Median per point: "
            f"{int(np.median(_a))} frames agree, {int(np.median(_sp))} see past."
        ), kind="success")
    else:  # empty layer, so the 3D view and the export still work
        checked_xyz, checked_rgb = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        _msg = mo.callout(mo.md(
            "Fuse the prompted depth first." if not len(prompt_xyz) else
            "Not checked with these tolerances yet → press **Check prompted points** (≈ 1 min)."
        ), kind="info")
    _msg
    return checked_rgb, checked_xyz


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Switches a browser tab's 3D view between orbiting and first person (look around from where you stand, walk with the keyboard).
    """)


@app.function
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
    Starts this notebook's 3D viewer on port 8081 (notebook 01 uses 8080). Runs once per session.
    """)


@app.cell
def _():
    import gc as _gc

    # A rerun of this cell must not leave the old server holding the port (viser would move to the next free one).
    for _old in [o for o in _gc.get_objects() if isinstance(o, viser.ViserServer)]:
        _old.stop()
    viewer = viser.ViserServer(host="0.0.0.0", port=8081)
    viewer.scene.set_up_direction("+z")
    # First person or orbit (switch below); a newly opened tab gets the current mode. Look-at 5 cm ahead (metres).
    camera_mode = {"first_person": True, "eye": 0.05}
    viewer.on_client_connect(lambda c: set_camera_mode(c, camera_mode["first_person"], camera_mode["eye"]))
    return camera_mode, viewer


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Toggles and point size for the 3D view.
    """)


@app.cell
def _():
    show_sparse_in = mo.ui.switch(value=True, label="COLMAP points")
    show_mvs_in = mo.ui.switch(value=True, label="Stereo (PatchMatch) points")
    show_prompt_in = mo.ui.switch(value=True, label="Prompted-depth points")
    show_checked_in = mo.ui.switch(value=True, label="Prompted, multi-view checked")
    point_size_in = mo.ui.slider(1, 50, step=1, value=10, show_value=True, label="Point size (mm)")
    first_person_in = mo.ui.switch(value=True, label="First-person camera (drag = look around, WASD/QE = move)")
    return (
        first_person_in,
        point_size_in,
        show_checked_in,
        show_mvs_in,
        show_prompt_in,
        show_sparse_in,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Applies the camera mode to every open viewer tab.
    """)


@app.cell
def _(camera_mode, first_person_in, viewer):
    camera_mode["first_person"] = first_person_in.value
    for _c in viewer.get_clients().values():
        set_camera_mode(_c, camera_mode["first_person"], camera_mode["eye"])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Draws the COLMAP, stereo and prompted-depth points in the viewer.
    """)


@app.cell
def _(
    cut_clouds,
    first_person_in,
    point_size_in,
    show_checked_in,
    show_mvs_in,
    show_prompt_in,
    show_sparse_in,
    viewer,
):
    _size = point_size_in.value / 1000  # mm → metres
    # The clouds after step 5's cut-outs (points inside the shapes removed).
    for _node, _k, _show in [("/colmap", "COLMAP points", show_sparse_in),
                             ("/stereo", "Stereo (PatchMatch) points", show_mvs_in),
                             ("/prompt_depth", "Prompted-depth points", show_prompt_in),
                             ("/prompt_checked", "Prompted, multi-view checked", show_checked_in)]:
        _h = viewer.scene.add_point_cloud(_node, *cut_clouds[_k], point_size=_size)
        _h.visible = _show.value
    _port = viewer.get_port()
    mo.vstack([
        mo.md("## 4 · Compare in 3D\nToggle the clouds: stereo keeps edges sharp, prompted depth also fills blank walls and floor."),
        mo.hstack([show_sparse_in, show_mvs_in, show_prompt_in, show_checked_in, point_size_in, first_person_in], justify="start", gap=2),
        mo.Html(f'<iframe src="http://localhost:{_port}" style="width:100%;height:680px;border:0;border-radius:8px"></iframe>'),
        mo.md(f"Full screen: <http://localhost:{_port}>"),
    ])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Starts the cut-out editor in the viewer (side panel), with the shapes saved for this dataset.
    """)


@app.cell
def _(dataset, scene_dir, viewer):
    cutout_editor = cutout_panel(viewer, load_settings(scene_dir, "cutouts").get(dataset.name, []))
    return (cutout_editor,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Controls for step 5: apply the shapes from the viewer, and write the 2D masks for training.
    """)


@app.cell
def _():
    cut_apply_btn = mo.ui.run_button(label="Apply cut-outs")
    mask_btn = mo.ui.run_button(label="Write masks")
    mo.vstack([
        mo.md(
            "## 5 · Cut out moving objects\n"
            "Things that moved during the capture (you, people, a pet) end up fused into the points where they stood "
            "still. In the viewer's side panel (**Cut-outs**), add a shape in front of the camera, click it to select it, "
            "drag the gizmo to move/rotate it and use the sliders to size it, then **Apply cut-outs**: the points inside "
            "are removed from all clouds (the 3D view above and the export below).  \n"
            "**Write masks** projects the shapes into every frame and writes COLMAP-style masks (`<image name>.png`, "
            "black = ignore) that notebook 03 uses to leave those pixels out of the training loss, so the splats don't "
            "grow the object back. Masks are plain silhouettes: whatever stands in front of a shape in a view is masked "
            "too; other views still cover it."
        ),
        mo.hstack([cut_apply_btn, mask_btn], justify="start", gap=1),
    ])
    return cut_apply_btn, mask_btn


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Takes the shapes from the viewer, saves them with the settings, and removes the points inside them from every cloud (`cut_clouds`, used by the 3D view and the export).
    """)


@app.cell
def _(
    checked_rgb,
    checked_xyz,
    cut_apply_btn,
    cutout_editor,
    dataset,
    mvs_rgb,
    mvs_xyz,
    prompt_rgb,
    prompt_xyz,
    scene_dir,
    sparse_rgb,
    sparse_xyz,
):
    cut_apply_btn  # pressing Apply re-runs this cell with the shapes as they are in the viewer now
    cutouts = cutout_editor["list"]()
    save_settings(scene_dir, "cutouts", load_settings(scene_dir, "cutouts") | {dataset.name: cutouts})
    _clouds = {
        "COLMAP points": (sparse_xyz, sparse_rgb),
        "Stereo (PatchMatch) points": (mvs_xyz, mvs_rgb),
        "Prompted-depth points": (prompt_xyz, prompt_rgb),
        "Prompted, multi-view checked": (checked_xyz, checked_rgb),
    }
    cut_clouds, _removed = {}, {}
    for _k, (_xyz, _rgb) in _clouds.items():
        _hit = inside_cutouts(_xyz, cutouts) if len(_xyz) and cutouts else np.zeros(len(_xyz), bool)
        cut_clouds[_k] = (_xyz[~_hit], _rgb[~_hit])
        _removed[_k] = int(_hit.sum())
    if cut_apply_btn.value:
        log_step(scene_dir, "cutouts", dict(dataset=str(dataset), shapes=cutouts), dict(removed=_removed))
    mo.callout(mo.md(
        f"**{len(cutouts)}** cut-out shape(s): " + ", ".join(s["name"] for s in cutouts) + ".  \nRemoved: "
        + ", ".join(f"{k} **{n:,}**" for k, n in _removed.items() if len(_clouds[k][0])) if cutouts else
        "No cut-out shapes yet → add them in the viewer's side panel, then **Apply cut-outs**."
    ), kind="success" if cutouts else "info")
    return cut_clouds, cutouts


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Writes the masks to `<dataset>/masks/cutouts_<hash>/` (hash of the shapes): one PNG per frame that a shape covers (frames without a file are unmasked), plus `cutouts.json` with the shapes and the masked share per frame.
    """)


@app.cell
def _(cutouts, dataset, image_ids, mask_btn, rec, scene_dir):
    mask_dir = dataset / "masks" / f"cutouts_{short_hash([{k: v for k, v in s.items() if k != 'name'} for s in cutouts])}"
    _meta = mask_dir / "cutouts.json"
    if mask_btn.value and cutouts and not _meta.exists():
        _meshes = [cutout_mesh(s) for s in cutouts]
        _share = {}
        for _i in mo.status.progress_bar(image_ids, title="Projecting the cut-outs into the frames", show_eta=True):
            _im = rec.image(_i)
            _m = cutout_mask(_meshes, _im, rec.camera(_im.camera_id))
            if (_m == 0).any():
                _p = mask_dir / f"{_im.name}.png"
                _p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(_p), _m)
                _share[_im.name] = round(float((_m == 0).mean()), 4)
        mask_dir.mkdir(parents=True, exist_ok=True)
        _meta.write_text(json.dumps(dict(shapes=cutouts, masked=_share), indent=2))
        log_step(scene_dir, "cutout_masks", dict(dataset=str(dataset), shapes=cutouts),
                 dict(mask_dir=str(mask_dir), frames=len(_share), mean_share=float(np.mean(list(_share.values()) or [0]))))
    masks_ready = _meta.exists()
    mask_shares = json.loads(_meta.read_text())["masked"] if masks_ready else {}
    mask_frame_in = mo.ui.slider(0, max(0, len(mask_shares) - 1), value=0, label="Masked frame (most masked first)",
                                 full_width=True)
    mo.vstack([
        mo.callout(mo.md(
            f"Masks for these shapes in `{mask_dir}`: **{len(mask_shares)}** of {len(image_ids)} frames touched, "
            f"{np.mean(list(mask_shares.values()) or [0]):.0%} of their pixels on average." if masks_ready else
            "Add cut-out shapes first." if not cutouts else
            f"No masks for the current shapes yet → press **Write masks** (→ `{mask_dir.name}`)."
        ), kind="success" if masks_ready else "info"),
        mask_frame_in if len(mask_shares) > 1 else mo.md(""),
    ])
    return mask_dir, mask_frame_in, mask_shares


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Shows one masked frame with the mask in red, to check that the shapes cover the object in 2D.
    """)


@app.cell
def _(dataset, mask_dir, mask_frame_in, mask_shares):
    mo.stop(not mask_shares)
    _name = sorted(mask_shares, key=lambda n: -mask_shares[n])[mask_frame_in.value]
    _rgb = read_rgb(dataset / "images" / _name)
    _cut = cv2.imread(str(mask_dir / f"{_name}.png"), cv2.IMREAD_GRAYSCALE) == 0
    _rgb[_cut] = (0.5 * _rgb[_cut] + [127, 0, 0]).astype(np.uint8)
    _s = 900 / max(_rgb.shape[:2])
    mo.vstack([
        mo.md(f"`{_name}`: {mask_shares[_name]:.0%} masked"),
        mo.image(cv2.resize(_rgb, None, fx=_s, fy=_s, interpolation=cv2.INTER_AREA)),
    ])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Controls for step 6: which point clouds go into the file for training.
    """)


@app.cell
def _(cut_clouds, scene_dir):
    _s = load_settings(scene_dir, "export")
    _counts = {k: len(x) for k, (x, _) in cut_clouds.items()}  # after step 5's cut-outs
    _avail = [k for k, n in _counts.items() if n]
    export_in = mo.ui.multiselect(_avail, value=[k for k in _s.get("clouds", _avail) if k in _avail],
                                  label="Point clouds to export")
    export_btn = mo.ui.run_button(label="Export init points")
    mo.vstack([
        mo.md(
            "## 6 · Export for training\n"
            "Writes the chosen clouds (as currently fused above, minus the cut-outs) into one PLY that notebook 03 starts the splats from. "
            "Available: " + ", ".join(f"{k} **{n:,}**" for k, n in _counts.items() if n) + "."
        ),
        export_in, export_btn,
    ])
    return export_btn, export_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Writes the chosen clouds to `<dataset>/init_points/<clouds>_<hash>.ply` (hash of the points, so a re-fused cloud gives a new file) with a `.json` next to it listing the sources (with the folder each was read from, for notebook 00's lineage) and the settings they were made with.
    """)


@app.cell
def _(
    cut_clouds,
    cutouts,
    dataset,
    export_btn,
    export_in,
    mask_dir,
    mirror_dir,
    mvs_points_dir,
    prompt_points_dir,
    scene_dir,
):
    _short = {"COLMAP points": "colmap", "Stereo (PatchMatch) points": "stereo", "Prompted-depth points": "prompt",
              "Prompted, multi-view checked": "checked"}
    _clouds = {k: (s, *cut_clouds[k]) for k, s in _short.items()}  # after step 5's cut-outs
    _sel = [k for k in _clouds if k in export_in.value]
    # Folder each cloud was read from (the checked cloud: the prompted points its votes belong to), for notebook 00's lineage.
    _dirs = {"COLMAP points": dataset / "sparse" / "0", "Stereo (PatchMatch) points": mvs_points_dir,
             "Prompted-depth points": prompt_points_dir, "Prompted, multi-view checked": prompt_points_dir}
    mo.stop(not _sel, mo.callout(mo.md("Pick at least one point cloud."), kind="info"))
    _xyz = np.concatenate([_clouds[k][1] for k in _sel]).astype(np.float32)
    _rgb = np.concatenate([_clouds[k][2] for k in _sel]).astype(np.uint8)
    export_path = dataset / "init_points" / (
        "+".join(_clouds[k][0] for k in _sel) + f"_{hashlib.sha1(_xyz.tobytes()).hexdigest()[:8]}.ply")

    if export_btn.value and not export_path.exists():
        save_settings(scene_dir, "export", dict(clouds=_sel))
        export_path.parent.mkdir(parents=True, exist_ok=True)
        trimesh.PointCloud(_xyz, colors=np.column_stack([_rgb, np.full(len(_rgb), 255, np.uint8)])).export(export_path)
        _info = dict(
            dataset=str(dataset), points=len(_xyz), sources={k: len(_clouds[k][1]) for k in _sel},
            source_dirs={k: str(_dirs[k]) for k in _sel},
            settings={s: load_settings(scene_dir, s) for s in ("mvs", "prompt_depth")},
            # Notebook 03 picks these masks by default (written by step 5's **Write masks**).
            cutouts=cutouts, masks=mask_dir.name if cutouts else None,
            mirrors=mirror_dir.name if mirror_dir else None,  # notebook 03's default mirror masks
        )
        export_path.with_suffix(".json").write_text(json.dumps(_info, indent=2, default=str))
        log_step(scene_dir, "export_points", dict(dataset=str(dataset), clouds=_sel,
                                                     source_dirs={k: str(_dirs[k]) for k in _sel}),
                 dict(path=str(export_path), points=len(_xyz)))

    mo.callout(mo.md(
        f"**{len(_xyz):,}** points → `{export_path}`  \nOpen notebook 03 and pick this file." if export_path.exists() else
        f"{len(_xyz):,} points selected → press **Export init points** (→ `{export_path.name}`)."
    ), kind="success" if export_path.exists() else "info")


if __name__ == "__main__":
    app.run()
