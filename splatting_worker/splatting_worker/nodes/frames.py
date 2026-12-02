"""Frame Scores and Pick Frames (BLENDER_PLAN.md §7, Input & frames).

Ported from notebooks/01_video_to_sparse.py: `score_frames`, `write_frames` (Pick Frames' bake).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..runtime import Job, JobError, node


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
    quality = int(job.settings.get("jpeg_quality", 95))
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
                        name = f"{i:06d}.jpg"
                        if not cv2.imwrite(str(d / name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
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
