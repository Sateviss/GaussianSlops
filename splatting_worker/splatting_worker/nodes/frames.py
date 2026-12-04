"""Frame Scores, Pick Frames, Transform Frames and Resize Frames (BLENDER_PLAN.md §7, Input & frames).

Ported from notebooks/01_video_to_sparse.py: `score_frames`, `write_frames` (Pick Frames' bake).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..images import frame_ext, read_image, write_image
from ..runtime import Job, JobError, node
from .exif import transformed_exif


def _decoder_threads(job: Job) -> None:
    n = int(job.perf.get("decoder_threads", 0) or 0)
    if n > 0:
        cv2.setNumThreads(n)


def _open(path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise JobError(f"OpenCV can't open {path}")
    return cap


def score_video(path, on_frames=None) -> tuple[np.ndarray, np.ndarray]:
    """Decode every frame once and keep only its timestamp and sharpness (variance of the Laplacian on a
    half-size grey copy). No pixels are stored. OpenCV applies the phone's rotation tag while decoding."""
    cap = _open(path)
    times, scores = [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
            small = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            scores.append(float(cv2.Laplacian(grey, cv2.CV_64F).var()))
            if on_frames and len(scores) % 30 == 0:
                on_frames(30)
    finally:
        cap.release()
    return np.asarray(times, np.float64), np.asarray(scores, np.float64)


def plot_scores(times, scores, title: str, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 3), dpi=100)
    ax.plot(times, scores, lw=0.6, color="#4c78a8")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("sharpness")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, max(float(times[-1]) if len(times) else 1.0, 1e-3))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


@node("frame_scores")
def frame_scores(job: Job) -> dict:
    """Outputs Video Frames (every decoded frame's time, per capture) and Sharpness, an Array on them."""
    _decoder_threads(job)
    media = job.input("videos")
    videos = [c for m in media for c in m.get("captures", []) if c.get("kind") == "video"]
    if not videos:
        raise JobError("no videos in the connected Media")
    total = sum(int(c.get("probe", {}).get("frame_count") or 0) for c in videos)
    job.progress.set(total=total or 1, message="scoring frames")
    frames, groups, info, images = [], [], {}, []
    for c in videos:
        job.progress.set(message=f"scoring {c['id']}")
        t, s = score_video(c["path"], on_frames=job.progress.advance)
        if len(t) == 0:
            raise JobError(f"no frames decoded from {c['path']}")
        rel = f"scores/{c['id']}.npz"  # capture ids look like "<folder>/<stem>"
        (job.out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        np.savez(job.out_dir / rel, times=t, scores=s)
        png = f"plots/{c['id']}.png"
        plot_scores(t, s, f"{c['id']}: sharpness per frame", job.out_dir / png)
        images.append(png)
        frames.append({**c, "times_file": rel, "n": int(len(t))})
        groups.append({"id": c["id"], "n": int(len(t)), "file": rel, "key": "scores", "plot": png})
        info[c["id"]] = f"{len(t)} frames, median sharpness {np.median(s):.0f}"
        print(f"{c['id']}: {len(t)} frames scored", flush=True)
    outputs = {
        "frames": {"type": "video_frames", "captures": frames},
        "sharpness": {"type": "array", "domain_of": "frames", "dtype": "float", "groups": groups},
    }
    return dict(outputs=outputs, info=info, images=images)


@node("pick_frames")
def pick_frames(job: Job) -> dict:
    """Decode again and write only the picked frames as JPEGs (grab() skips without converting). Which frames
    is decided by the add-on (its `sample_sharpest` / `sample_uniform`) and arrives as the job's plan."""
    _decoder_threads(job)
    ext = frame_ext(job.settings)
    caps = [c for c in job.plan.get("captures", []) if c.get("kind") == "video"]
    if not caps:
        raise JobError("no frames picked")
    total = sum(max(c["indices"]) + 1 for c in caps if c.get("indices"))
    job.progress.set(total=total or 1, message="writing frames")
    out, info = [], {}
    for c in caps:
        wanted = {int(i) for i in c.get("indices", [])}
        times = dict(zip(c.get("indices", []), c.get("times", [])))
        rel_dir = f"images/{c['id']}"
        d = job.out_dir / rel_dir
        d.mkdir(parents=True, exist_ok=True)
        cap = _open(c["path"])
        names, kept_idx, kept_t, size, i = [], [], [], (0, 0), 0
        last = max(wanted) if wanted else -1
        try:
            while i <= last and cap.grab():
                if i in wanted:
                    ok, frame = cap.retrieve()
                    if ok:
                        name = f"{i:06d}{ext}"
                        if not write_image(d / name, frame, job.settings):
                            raise JobError(f"could not write {d / name}")
                        names.append(name)
                        kept_idx.append(i)
                        kept_t.append(times.get(i))
                        size = (frame.shape[1], frame.shape[0])
                i += 1
                if i % 30 == 0:
                    job.progress.advance(30)
        finally:
            cap.release()
        missing = len(wanted) - len(names)
        if missing:
            print(f"WARNING {c['id']}: {missing} chosen frames could not be decoded", flush=True)
        keep = {k: v for k, v in c.items() if k not in ("indices", "times", "scores", "plot")}
        out.append({**keep, "dir": rel_dir, "names": names, "indices": kept_idx, "times": kept_t,
                    "width": size[0], "height": size[1]})
        picked = job.plan.get("info", {}).get(c["id"]) or f"{len(names)} frames"
        info[c["id"]] = f"{picked} · {size[0]}×{size[1]}"
    return dict(outputs={"frames": {"type": "frames", "space": {"kind": "raw"}, "captures": out}}, info=info)


_ROTATE = {"CW90": cv2.ROTATE_90_CLOCKWISE, "180": cv2.ROTATE_180, "CCW90": cv2.ROTATE_90_COUNTERCLOCKWISE}


def transform_image(img: np.ndarray, s: dict) -> np.ndarray:
    """Crop (shares of each side), flip, rotate in quarter turns, then scale. Same sizes as the add-on's
    `transformed_size`."""
    h, w = img.shape[:2]
    x0, x1 = round(w * s.get("crop_left", 0.0)), w - round(w * s.get("crop_right", 0.0))
    y0, y1 = round(h * s.get("crop_top", 0.0)), h - round(h * s.get("crop_bottom", 0.0))
    img = img[y0:y1, x0:x1]
    fx, fy = bool(s.get("flip_x")), bool(s.get("flip_y"))
    if fx or fy:
        img = cv2.flip(img, -1 if fx and fy else 1 if fx else 0)
    if s.get("rotate", "NONE") in _ROTATE:
        img = cv2.rotate(img, _ROTATE[s["rotate"]])
    k = float(s.get("scale", 1.0))
    if k != 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    return np.ascontiguousarray(img)


def refocus(c: dict, before: tuple, after: tuple, scale: float) -> None:
    """Keep a capture's start focal (EXIF, attached intrinsics) right after cropping/rotating/scaling: the focal in
    pixels scales with `scale` only, while "× long side" is relative to the new long side."""
    k = scale * max(before) / max(max(after), 1)
    for key in ("exif", "intrinsics"):
        d = c.get(key)
        if d and d.get("focal_factor"):
            d = c[key] = dict(d, focal_factor=round(float(d["focal_factor"]) * k, 6))
            if key == "exif":
                f_px = d["focal_factor"] * max(after)
                d.update(width=after[0], height=after[1],
                         focal_35mm=round(f_px * float(np.hypot(36, 24)) / float(np.hypot(*after)), 1))


def resize_geometry(w: int, h: int, s: dict) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Resize Frames' plan for a w×h frame: (scale, size after scaling, centred crop box x, y, width, height).
    Same as the add-on's `resize_geometry` (core/frames.py)."""
    if s.get("mode", "LONG_SIDE") == "LONG_SIDE":
        k = s["long_side"] / max(w, h)
        tw = th = None
    else:
        tw, th = s["width"], s["height"]
        if s.get("match_orientation", True) and (h > w) != (th > tw) and h != w and th != tw:
            tw, th = th, tw
        k = max(tw / w, th / h) if s.get("crop", True) else min(tw / w, th / h)
    if s.get("no_enlarge", True):
        k = min(k, 1.0)
    sw, sh = max(1, round(w * k)), max(1, round(h * k))
    ow, oh = (min(sw, tw), min(sh, th)) if tw and s.get("crop", True) else (sw, sh)
    return k, (sw, sh), ((sw - ow) // 2, (sh - oh) // 2, ow, oh)


def resize_image(img: np.ndarray, s: dict) -> tuple[np.ndarray, float]:
    """The resized (and centre-cropped) frame and its scale."""
    h, w = img.shape[:2]
    k, (sw, sh), (x0, y0, ow, oh) = resize_geometry(w, h, s)
    if (sw, sh) != (w, h):
        img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    return np.ascontiguousarray(img[y0:y0 + oh, x0:x0 + ow]), k


def rewrite_frames(job: Job, fn, message: str, h: dict | None = None, folder: str = "images") -> dict:
    """Write every frame of every capture of `h` (default: the Frames input) through `fn(img) -> (img, scale)` into
    `<folder>/<capture>/` with the same names (extension of the Format). A start focal the frames carry (EXIF,
    attached intrinsics) follows the new geometry; photos keep their EXIF, updated. Frames already written by an
    interrupted bake are kept (written under a temporary name, then renamed). Returns the Frames output."""
    from concurrent.futures import ThreadPoolExecutor
    import os

    s, ext = job.settings, frame_ext(job.settings)
    h = job.input("frames") if h is None else h
    root = Path(h.get("bake_dir") or "")
    caps = h.get("captures", [])
    job.progress.set(total=sum(len(c.get("names", [])) for c in caps) or 1, message=message)
    out, info = [], {}
    for c in caps:
        src = root / c["dir"]  # absolute dirs (photos, Join of Frames) stay absolute
        rel_dir = f"{folder}/{c['id']}"
        d = job.out_dir / rel_dir
        d.mkdir(parents=True, exist_ok=True)
        names = [Path(n).with_suffix(ext).name for n in c.get("names", [])]
        if len(set(n.lower() for n in names)) != len(names):
            raise JobError(f"{c['id']}: two frames differ only by extension, so their {ext} names collide")

        def one(pair):
            name_in, name_out = pair
            dst = d / name_out
            if not dst.is_file():
                img = read_image(src / name_in)
                if img is None:
                    raise JobError(f"can't read {src / name_in}")
                before = img.shape[1], img.shape[0]
                img, k = fn(img)
                exif = None
                if c.get("kind") != "video":  # photos keep their EXIF, updated (frames from video have none)
                    exif = transformed_exif(src / name_in, before, (img.shape[1], img.shape[0]), k)
                tmp = dst.with_name(dst.stem + ".part" + ext)
                if not write_image(tmp, img, s, exif=exif):
                    raise JobError(f"could not write {tmp}")
                os.replace(tmp, dst)
                size = img.shape[1], img.shape[0]
            else:
                size = None
            job.progress.advance(1)
            return size

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
            sizes = [x for x in pool.map(one, zip(c.get("names", []), names)) if x]
        if sizes:
            size = sizes[0]
        else:  # everything was already written: read one back
            img = read_image(d / names[0]) if names else None
            size = (img.shape[1], img.shape[0]) if img is not None else (0, 0)
        first = read_image(src / c["names"][0]) if c.get("names") else None
        new = {**c, "dir": rel_dir, "names": names, "width": size[0], "height": size[1]}
        if first is not None:
            refocus(new, (first.shape[1], first.shape[0]), size, fn(first)[1])
        out.append(new)
        sizes_all = sorted(set(sizes))
        mixed = f" (and {len(sizes_all) - 1} other sizes)" if len(sizes_all) > 1 else ""
        info[c["id"]] = f"{len(names)} frames · {size[0]}×{size[1]}{mixed}"
        print(f"{c['id']}: {len(names)} frames → {size[0]}×{size[1]}{mixed}", flush=True)
    return dict(outputs={"frames": {"type": "frames", "space": h.get("space") or {"kind": "raw"}, "captures": out}},
                info=info)


@node("transform_frames")
def transform_frames(job: Job) -> dict:
    """Crop / flip / rotate / scale every frame of every capture."""
    k = float(job.settings.get("scale", 1.0))
    return rewrite_frames(job, lambda img: (transform_image(img, job.settings), k), "transforming frames")


def resize_views(job: Job, vh: dict) -> dict:
    """Views: the frames resized like any frames into `views/`, and the model in `views/sparse` with every camera
    resized the same way (focal and principal point scaled, the principal point moved by the crop) and every 2D
    observation with it, so the cameras still match their pixels. Pinhole cameras only (Undistort's)."""
    import pycolmap

    from .sfm import export_model

    done = rewrite_frames(job, lambda img: resize_image(img, job.settings), "resizing views", vh, "views")
    caps = done["outputs"]["frames"]["captures"]
    rename = {f"{c0['id']}/{a}": f"{c0['id']}/{b}"
              for c0, c1 in zip(vh.get("captures", []), caps) for a, b in zip(c0.get("names", []), c1["names"])}
    job.progress.set(message="resizing the cameras")
    rec = pycolmap.Reconstruction(str(Path(vh["bake_dir"]) / vh["model"]))
    moves = {}
    for cid, cam in rec.cameras.items():
        if cam.model.name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise JobError(f"camera {cid} is {cam.model.name}: Views must be undistorted (pinhole)")
        k, (sw, sh), (x0, y0, ow, oh) = resize_geometry(cam.width, cam.height, job.settings)
        sx, sy = sw / cam.width, sh / cam.height
        p = np.asarray(cam.params, np.float64)
        if cam.model.name == "PINHOLE":
            p = np.array([p[0] * sx, p[1] * sy, p[2] * sx - x0, p[3] * sy - y0])
        else:  # one focal: the two scales differ only by rounding
            p = np.array([p[0] * (sx + sy) / 2, p[1] * sx - x0, p[2] * sy - y0])
        cam.width, cam.height, cam.params = ow, oh, p
        moves[cid] = (np.array([sx, sy]), np.array([x0, y0], np.float64))
    for iid in rec.reg_image_ids():
        im = rec.image(iid)
        im.name = rename.get(im.name, im.name)
        scale, off = moves[im.camera_id]
        for p2 in im.points2D:
            p2.xy = np.asarray(p2.xy) * scale - off
    sparse = job.out_dir / "views" / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)
    rec.write(str(sparse))
    export_model(rec, job.out_dir / "views")
    (job.out_dir / "views" / "points.npz").unlink(missing_ok=True)
    out = {k: v for k, v in vh.items() if k not in ("bake_dir", "hash", "ready", "captures", "file", "model", "keep")}
    out.update(captures=caps, file="views/cameras.npz", model="views/sparse", n=rec.num_reg_images())
    return dict(outputs={"views": out}, info=done["info"])


@node("resize_frames")
def resize_frames(job: Job) -> dict:
    """Bring every frame to one size: long side, or a width × height filled (centre crop) or fitted. Views: their
    cameras are resized with the frames."""
    outputs, info = {}, {}
    if job.input("frames", required=False):
        r = rewrite_frames(job, lambda img: resize_image(img, job.settings), "resizing frames")
        outputs.update(r["outputs"])
        info.update(r["info"])
    vh = job.input("views", required=False)
    if vh:
        r = resize_views(job, vh)
        outputs.update(r["outputs"])
        info.update({k if not outputs.get("frames") else f"views {k}": v for k, v in r["info"].items()})
    return dict(outputs=outputs, info=info)
