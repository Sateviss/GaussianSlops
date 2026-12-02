import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="01 · Scene → COLMAP sparse model")

with app.setup:
    import base64
    import hashlib
    import json
    import os
    import re
    import shutil
    import sqlite3
    import subprocess
    import sys
    import threading
    import time
    from contextlib import closing
    from pathlib import Path

    import cv2
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import pycolmap
    import viser
    import wurlitzer
    from PIL import ExifTags, Image
    from plotly.colors import qualitative
    from plotly.subplots import make_subplots

    # pycolmap's bundled curl doesn't know where Ubuntu keeps CA certificates; without this,
    # COLMAP's automatic downloads (e.g. the vocab tree) fail and abort the kernel.
    os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")

    # COLMAP logs through glog to stderr; run_logged() below captures it per step.
    pycolmap.logging.minloglevel = 0
    pycolmap.logging.logtostderr = True

    VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv"}
    PHOTO_EXTS = {".jpg", ".jpeg", ".png"}
    # COLMAP's own default SIFT vocabulary tree ("url;filename;sha256"): COLMAP downloads and caches it on first use.
    DEFAULT_VOCAB_TREE = (
        "https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin;"
        "vocab_tree_faiss_flickr100K_words256K.bin;96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc"
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Video → COLMAP sparse model

    **Video → frames → features → matching → mapping → health checks → 3D view → scale → prune → undistort.**

    Every slow step runs only when you press its button. Results are stored on disk in a
    folder named after the parameters that produced them, so changing a setting never
    reuses a stale database (chat §4), and reopening the notebook picks up finished steps.
    Each step also writes `data/<scene>/runs/<step>.json`, which Claude reads to see what happened.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Helpers

    Small functions used by the steps below. Everything COLMAP-specific happens in the step cells.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Converts a Windows path (`C:\…`) to its WSL form (`/mnt/c/…`), so paths can be pasted from Explorer.
    """)


@app.function
def to_linux_path(p: str) -> Path:
    """Accept a Windows path (as copied from Explorer, quotes included) or a Linux path."""
    p = p.strip().strip('"').strip("'")
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m:
        p = f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    return Path(p).expanduser()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads a video's size, frame rate, duration, rotation and HDR flags with ffprobe.
    """)


@app.function
def probe_video(path: Path) -> dict:
    """ffprobe the first video stream plus the container's metadata tags (make/model, creation time,
    GPS location, …). Phones store portrait video as landscape + a rotation tag; decoders apply it,
    so the *displayed* size is what COLMAP sees."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames,codec_name,pix_fmt,color_transfer"
            ":stream_side_data=rotation:stream_tags:format=duration:format_tags",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    s = info["streams"][0]
    rotation = 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(float(sd["rotation"]))
    if not rotation and "rotate" in s.get("tags", {}):
        rotation = int(s["tags"]["rotate"])
    num, den = (s.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    w, h = int(s["width"]), int(s["height"])
    if abs(rotation) % 180 == 90:
        w, h = h, w
    transfer = s.get("color_transfer", "unknown")
    boring = {"major_brand", "minor_version", "compatible_brands", "handler_name", "vendor_id", "language", "encoder"}
    tags = {k: v for k, v in (s.get("tags", {}) | info["format"].get("tags", {})).items() if k not in boring}
    return dict(
        width=w, height=h, rotation=rotation, fps=fps,
        duration=float(info["format"]["duration"]),
        frame_count=int(s.get("nb_frames") or 0),
        codec=s.get("codec_name", "?"), color_transfer=transfer,
        hdr=transfer in ("smpte2084", "arib-std-b67"),
        metadata=tags,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads a photo's size and EXIF metadata (camera, focal length, date).
    """)


@app.function
def read_exif(path) -> dict:
    """Size and camera EXIF of a photo (COLMAP itself reads the focal length from EXIF)."""
    with Image.open(path) as im:
        exif = im.getexif()
        tags = {ExifTags.TAGS.get(k, k): v for k, v in (dict(exif) | dict(exif.get_ifd(ExifTags.IFD.Exif))).items()}
        size = im.size
    keep = ["Make", "Model", "LensModel", "FocalLength", "FocalLengthIn35mmFilm", "DateTimeOriginal", "Orientation"]
    meta = {k: (float(tags[k]) if k == "FocalLength" else str(tags[k])) for k in keep if k in tags}
    return dict(width=size[0], height=size[1], metadata=meta)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Short hash of a settings dict, used in folder names: new settings → new folder, never a stale database.
    """)


@app.function
def short_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Converts a focal length in pixels to its 35 mm equivalent (same diagonal field of view).
    """)


@app.function
def equiv_35mm(f_px: float, width: int, height: int) -> float:
    """35 mm-equivalent focal length (mm) of a focal length in pixels: the same diagonal field of view as on a
    36 × 24 mm frame (diagonal 43.27 mm), the convention phones write to EXIF `FocalLengthIn35mmFilm`."""
    return float(f_px) * float(np.hypot(36, 24)) / float(np.hypot(width, height))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Writes `runs/<step>.json` and appends to `runs/history.jsonl`: the record of every step's settings and results.
    """)


@app.function
def log_step(scene_dir: Path, step: str, params: dict, result: dict) -> None:
    """Machine-readable record of each step (latest per step + full history)."""
    runs = Path(scene_dir) / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    rec = dict(step=step, time=time.strftime("%Y-%m-%d %H:%M:%S"), params=params, result=result)
    (runs / f"{step}.json").write_text(json.dumps(rec, indent=2, default=str))
    with open(runs / "history.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Runs a COLMAP call with its log streaming into the cell and saved to a file; returns the runtime.
    """)


@app.function
def run_logged(fn, log_path, title: str) -> float:
    """Run a COLMAP call with its C++ log (glog → stderr) streaming into this cell's console,
    and save a copy to `log_path`. Returns the runtime in seconds."""

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, text):
            for s in self.streams:
                s.write(text)

        def flush(self):
            for s in self.streams:
                s.flush()

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with (
        open(log_path, "w", buffering=1) as log,
        mo.status.spinner(title=title),
        wurlitzer.pipes(stdout=Tee(sys.stdout, log), stderr=Tee(sys.stderr, log)),
    ):
        fn()
    return time.time() - t0


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads an image as a small RGB thumbnail.
    """)


@app.function
def read_small(path, long_side: int = 256) -> np.ndarray:
    """RGB thumbnail (decoded at 1/4 size first, so it's fast on 1080p/4K frames)."""
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    s = long_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Encodes an RGB image as JPEG bytes for display.
    """)


@app.function
def jpeg_bytes(rgb: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Decodes a video once and computes a sharpness score per frame (no frames are written).
    """)


@app.function
def score_frames(video_path, on_progress=None) -> dict:
    """Pass 1: decode every frame once and keep only its timestamp and sharpness
    (variance of the Laplacian on a half-size grey copy). No frames are stored.
    OpenCV applies the phone's rotation tag while decoding."""
    cap = cv2.VideoCapture(str(video_path))
    times, scores = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        grey = cv2.cvtColor(cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        scores.append(float(cv2.Laplacian(grey, cv2.CV_64F).var()))
        if on_progress and len(scores) % 30 == 0:
            on_progress(30)
    cap.release()
    return dict(times=times, scores=scores)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Marks blurry frames (sharpness well below the local median) and keeps the sharpest frame per 1/N second.
    """)


@app.function
def sample_frames(times, scores, keep_fps: float, blur_ratio: float, window: int):
    """Filter, then sample: a frame is blurry if its sharpness is below blur_ratio × the median
    of its `window` neighbours; from the remaining frames keep, for every 1/keep_fps-second
    tick, the one closest to the tick. Returns (non-blurry mask, kept frame indices)."""
    s, t = np.asarray(scores), np.asarray(times)
    local = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(s, window // 2, mode="edge"), window), axis=1)
    sharp = s >= blur_ratio * local
    tick = np.round(t * keep_fps).astype(int)
    cand = np.flatnonzero(sharp)
    order = cand[np.lexsort((np.abs(t[cand] - tick[cand] / keep_fps), tick[cand]))]
    _, first = np.unique(tick[order], return_index=True)
    return sharp, np.sort(order[first])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Decodes the video again and writes only the selected frames as JPEGs.
    """)


@app.function
def write_frames(video_path, indices, out_dir, on_progress=None) -> dict:
    """Pass 2: decode again and write only the chosen frames as JPEGs.
    grab() advances without converting the frames we skip; retrieve() only for the chosen ones."""
    wanted = set(int(i) for i in indices)
    cap = cv2.VideoCapture(str(video_path))
    names, size, i = [], (0, 0), 0
    while cap.grab():
        if i in wanted:
            _, frame = cap.retrieve()
            name = f"{i:06d}.jpg"
            cv2.imwrite(str(Path(out_dir) / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            names.append(name)
            size = (frame.shape[1], frame.shape[0])
        i += 1
        if on_progress and i % 30 == 0:
            on_progress(30)
    cap.release()
    return dict(names=names, indices=sorted(wanted), width=size[0], height=size[1])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Grabs one frame from a video for the preview.
    """)


@app.function
def read_video_frame(video_path, index: int, long_side: int = 960) -> np.ndarray:
    """Decode a single frame on demand (for previews) as an RGB array."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return np.zeros((16, 16, 3), np.uint8)
    s = long_side / max(frame.shape[:2])
    if s < 1:
        frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reads one section's saved UI settings from `data/<scene>/settings.json`.
    """)


@app.function
def load_settings(scene_dir, section: str) -> dict:
    """Saved UI settings for one section of this scene (data/<scene>/settings.json), or {}."""
    f = Path(scene_dir) / "settings.json"
    return json.loads(f.read_text()).get(section, {}) if f.exists() else {}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Saves one section's UI settings, so they come back after a restart.
    """)


@app.function
def save_settings(scene_dir, section: str, values: dict) -> None:
    """Remember the current UI settings of a section, so they survive restarts."""
    f = Path(scene_dir) / "settings.json"
    data = json.loads(f.read_text()) if f.exists() else {}
    if data.get(section) != values:
        data[section] = values
        f.write_text(json.dumps(data, indent=2, default=str))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Guesses an upright orientation (gravity from how the phone was held, origin on the floor): the starting point for alignment.
    """)


@app.function
def auto_upright(rec):
    """First guess for an upright frame. Phones are held upright, so the cameras' image-down
    axes average to gravity; the average viewing direction (made horizontal) becomes +y.
    Origin: horizontal median of the 3D points, at floor height (2nd percentile along up).
    Returns (origin, R) where R's columns are the new x, y, z (= up) in model coordinates."""
    rots = [rec.image(i).cam_from_world().inverse().rotation.matrix() for i in rec.reg_image_ids()]
    up = -np.mean([r[:, 1] for r in rots], axis=0)
    up /= np.linalg.norm(up)
    fwd = np.mean([r[:, 2] for r in rots], axis=0)
    fwd -= fwd.dot(up) * up
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 1.0, 0.0])
    y = fwd / np.linalg.norm(fwd)
    R = np.column_stack([np.cross(y, up), y, up])
    xyz = np.array([p.xyz for p in rec.points3D.values()]) if rec.num_points3D() else np.array(
        [rec.image(i).projection_center() for i in rec.reg_image_ids()])
    height = xyz @ up
    origin = np.median(xyz, axis=0)
    origin += (np.percentile(height, 2) - origin @ up) * up
    return origin, R


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Background thread: draws each new snapshot of the growing model in the viewer while mapping runs.
    """)


@app.function
def watch_snapshots(snapshot_dir, viewer, stop, interval: float = 2.0) -> None:
    """Live view while COLMAP maps (run in a background thread until `stop` is set).

    COLMAP writes a full snapshot of the growing model every N registered frames. Each new,
    completely written snapshot is drawn in the viewer (points + camera positions), and all
    older snapshots are deleted, so only the latest one is ever kept on disk."""
    shown = None
    while not stop.wait(interval):
        snaps = sorted(
            (d for d in Path(snapshot_dir).iterdir() if (d / "points3D.bin").exists()),
            key=lambda d: d.stat().st_mtime,
        )
        if not snaps or snaps[-1] == shown:
            continue
        latest = snaps[-1]
        if time.time() - max(f.stat().st_mtime for f in latest.iterdir()) < 1.0:
            continue  # COLMAP may still be writing it
        try:
            rec = pycolmap.Reconstruction(latest)
        except Exception:
            continue
        centers = np.array([rec.image(i).projection_center() for i in rec.reg_image_ids()], np.float32)
        # 1st-99th percentile: a few cameras the mapper puts kilometres away must not set the size
        extent = float(np.ptp(np.percentile(centers, [1, 99], axis=0), axis=0).max() or 1.0) if len(centers) > 1 else 1.0
        pts = list(rec.points3D.values())
        if pts:
            viewer.scene.add_point_cloud(
                "/live/points",
                points=np.array([p.xyz for p in pts], np.float32),
                colors=np.array([p.color for p in pts], np.uint8),
                point_size=extent * 0.002,
            )
        if len(centers):
            viewer.scene.add_point_cloud("/live/cameras", points=centers, colors=(230, 60, 60), point_size=extent * 0.01)
        for old in snaps[:-1]:
            shutil.rmtree(old, ignore_errors=True)
        shown = latest


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Runs one SQL query on the COLMAP database.
    """)


@app.function
def db_query(db_path, sql: str, args=()) -> list:
    """Read-only query on a COLMAP database (safe while COLMAP is writing)."""
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)) as con:
        return con.execute(sql, args).fetchall()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Builds the image × image matrix of verified matches from the database, for the match plots.
    """)


@app.function
def match_matrix(db_path):
    """Verified inlier counts between every pair of images, in filename order."""
    names = dict(db_query(db_path, "SELECT image_id, name FROM images"))
    ids = sorted(names, key=names.get)
    order = {iid: k for k, iid in enumerate(ids)}
    M = np.zeros((len(ids), len(ids)), np.int32)
    for pair_id, rows in db_query(db_path, "SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0"):
        id2 = pair_id % 2147483647
        id1 = (pair_id - id2) // 2147483647
        if id1 in order and id2 in order:
            M[order[id1], order[id2]] = M[order[id2], order[id1]] = rows
    return M, [names[i] for i in ids]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Summarises a reconstruction: registered images, points, reprojection error, track length, and one row per camera.
    """)


@app.function
def model_stats(rec) -> dict:
    """Summary of a reconstruction plus one row per camera (one camera per capture folder)."""
    images_per_cam, folder = {}, {}
    for iid in rec.reg_image_ids():
        im = rec.image(iid)
        images_per_cam[im.camera_id] = images_per_cam.get(im.camera_id, 0) + 1
        folder.setdefault(im.camera_id, Path(im.name).parent.as_posix())
    cams = []
    for cid, cam in rec.cameras.items():
        K = cam.calibration_matrix()
        cams.append(dict(
            camera_id=cid, folder=folder.get(cid, "?"), model=cam.model.name, images=images_per_cam.get(cid, 0),
            width=cam.width, height=cam.height,
            fx=round(float(K[0, 0]), 1), fy=round(float(K[1, 1]), 1),
            cx=round(float(K[0, 2]), 1), cy=round(float(K[1, 2]), 1),
            f_over_long_side=round(float(K[0, 0]) / max(cam.width, cam.height), 3),
            params=[round(float(v), 4) for v in cam.params],
        ))
    return dict(
        registered=rec.num_reg_images(),
        points=rec.num_points3D(),
        reproj_px=round(rec.compute_mean_reprojection_error(), 3),
        track_len=round(rec.compute_mean_track_length(), 2),
        cameras=cams,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Finds ArUco markers in one image and returns their corners (sub-pixel, COLMAP pixel convention).
    """)


@app.function
def detect_aruco(path, dictionary: str) -> list:
    """ArUco markers in one image: [(marker id, 4×2 corners)]. Corners are sub-pixel refined, in
    COLMAP's pixel convention (pixel centres at +0.5), in the marker's own order (clockwise from its
    top-left), so corner k is the same physical corner in every image."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)
    corners, ids, _ = det.detectMarkers(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
    return [] if ids is None else [(int(i), c[0].astype(np.float64) + 0.5) for c, i in zip(corners, ids.ravel())]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Triangulates every marker corner seen in ≥ 3 registered frames, with COLMAP's RANSAC triangulation.
    """)


@app.function
def triangulate_corners(rec, detections: dict, max_error_px: float = 3.0) -> dict:
    """3D position of every marker corner seen in ≥ 3 registered images, using COLMAP's own RANSAC
    triangulation (`pycolmap.estimate_triangulation`; it goes through each camera model, so lens
    distortion is handled). `detections`: image id → detect_aruco() output.
    Returns (marker id, corner index) → (xyz, number of inlier views)."""
    obs = {}
    for iid, dets in detections.items():
        for mid, c in dets:
            for k in range(4):
                obs.setdefault((mid, k), []).append((iid, c[k]))
    opts = pycolmap.EstimateTriangulationOptions()
    opts.min_tri_angle = np.deg2rad(2)
    out = {}
    for key, lst in obs.items():
        if len(lst) < 3:
            continue
        ims = [rec.image(i) for i, _ in lst]
        cams = [rec.camera(im.camera_id) for im in ims]
        # The residual is an angle: convert the pixel threshold with the mean focal length.
        opts.ransac.max_error = max_error_px / float(np.mean([c.calibration_matrix()[0, 0] for c in cams]))
        res = pycolmap.estimate_triangulation(
            np.array([xy for _, xy in lst]), [im.cam_from_world() for im in ims], cams, opts)
        if res is not None:
            out[key] = (np.asarray(res["xyz"], float).ravel(), int(np.sum(res["inliers"])))
    return out


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Measures the four side lengths of each marker whose corners were all triangulated.
    """)


@app.function
def marker_sides(corners: dict) -> dict:
    """Side lengths (model units) of every marker whose four corners were all triangulated."""
    out = {}
    for mid in sorted({m for m, _ in corners}):
        if all((mid, k) in corners for k in range(4)):
            c = np.array([corners[(mid, k)][0] for k in range(4)])
            out[mid] = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
    return out


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Finds ArUco markers in every registered frame, remembering each frame's result for the session (steps 7 and 8 share it).
    """)


@app.function
def detect_markers(rec, frames_root, dictionary: str, cache: dict) -> dict:
    """ArUco detections in every registered frame of `rec`: image id → detect_aruco() output (frames
    without markers left out). `cache` ((dictionary, frame name) → detections) keeps them for the session,
    so step 7, step 8 and a re-aligned model never detect the same frame twice."""
    todo = [i for i in rec.reg_image_ids() if (dictionary, rec.image(i).name) not in cache]
    for i in mo.status.progress_bar(todo, title="Detecting ArUco markers") if todo else []:
        cache[(dictionary, rec.image(i).name)] = detect_aruco(Path(frames_root) / rec.image(i).name, dictionary)
    dets = {i: cache[(dictionary, rec.image(i).name)] for i in rec.reg_image_ids()}
    return {i: d for i, d in dets.items() if d}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Origin and axes from chosen markers: one marker → its own centre and axes; several → the plane through all their corners.
    """)


@app.function
def tag_frame(quads: list, up_hint=None):
    """Origin and axes from marker corner quads (4×3 each, in detect_aruco()'s order: top-left, top-right,
    bottom-right, bottom-left). One marker: its own frame, x along its top edge, y towards its top, z out of
    its printed face. Several: z = normal of the best-fit plane through all corners (SVD), on the side the
    faces point to (if they face sideways, e.g. tags on different walls: the side of `up_hint`); x = the markers' average top edge, projected into that plane.
    Returns (origin = mean marker centre, R with columns x, y, z, farthest corner's distance from the plane)."""
    quads = [np.asarray(q, float) for q in quads]
    tops = [(c[1] - c[0]) + (c[2] - c[3]) for c in quads]  # left → right
    ups = [(c[0] - c[3]) + (c[1] - c[2]) for c in quads]  # bottom → top
    faces = [np.cross(t, u) for t, u in zip(tops, ups)]
    pts = np.vstack(quads)
    origin = np.mean([c.mean(0) for c in quads], axis=0)
    if len(quads) == 1:
        z = faces[0]
    else:
        z = np.linalg.svd(pts - pts.mean(0))[2][2]
        side = z @ np.mean([f / np.linalg.norm(f) for f in faces], axis=0)
        if abs(side) < 0.5 and up_hint is not None:
            side = z @ np.asarray(up_hint, float)
        z = z if side >= 0 else -z
    z = z / np.linalg.norm(z)
    x = np.sum([t / np.linalg.norm(t) for t in tops], axis=0)
    x -= (x @ z) * z
    if np.linalg.norm(x) < 1e-6:  # top edges cancel out: any direction in the plane
        x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    return origin, np.column_stack([x, np.cross(z, x), z]), float(np.abs((pts - origin) @ z).max())


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Measures every 3D point once: reprojection error, how many frames see it, its largest triangulation angle, and how far it lies outside the area the cameras covered.
    """)


@app.function
def point_metrics(rec) -> dict:
    """Per-point numbers for the floater filters, computed once per model: COLMAP point id, position,
    colour, mean reprojection error (px), track length (frames that see the point), largest
    triangulation angle between any two of those frames (°), and distance outside the box spanned by
    the camera centres (model units)."""
    ids = np.fromiter(rec.points3D.keys(), np.int64)
    pts = [rec.points3D[i] for i in ids]
    centers = {i: rec.image(i).projection_center() for i in rec.reg_image_ids()}
    tracks = [[e.image_id for e in p.track.elements] for p in pts]
    track_len = np.array([len(t) for t in tracks])
    xyz = np.array([p.xyz for p in pts])
    rays = np.array([centers[i] for t in tracks for i in t]) - np.repeat(xyz, track_len, axis=0)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    off = np.concatenate([[0], np.cumsum(track_len)])
    tri = np.array([np.degrees(np.arccos(np.clip((r @ r.T).min(), -1, 1)))
                    for r in (rays[a:b] for a, b in zip(off[:-1], off[1:]))])
    cams = np.array(list(centers.values()))
    outside = np.linalg.norm(np.maximum(np.maximum(cams.min(0) - xyz, xyz - cams.max(0)), 0), axis=1)
    cam_pos = np.zeros((max(centers) + 1, 3))  # camera centre by image id (for the mirror filter)
    cam_pos[list(centers)] = cams
    return dict(ids=ids, xyz=xyz.astype(np.float32), rgb=np.array([p.color for p in pts], np.uint8), error=np.array([p.error for p in pts]),
                track_len=track_len, tri_angle=tri, outside=outside,
                track_images=np.concatenate(tracks).astype(np.int64) if tracks else np.zeros(0, np.int64),
                track_off=off, cam_pos=cam_pos)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Mean distance from each point to its k nearest neighbours (scipy KD-tree); isolated floaters have large values.
    """)


@app.function
def knn_mean_distance(xyz, k: int) -> np.ndarray:
    """Mean distance from each point to its k nearest neighbours (scipy KD-tree). Isolated points
    (floaters) have large values: this is the classic statistical outlier removal."""
    from scipy.spatial import cKDTree

    d, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    return d[:, 1:].mean(1)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A mirror plane's frame. A mirror is a rectangle: position, rotation (`wxyz`) and size (width, height). Its own x runs along the width, y along the height, z is the normal (towards the reflecting side once `orient_mirror` has run).
    """)


@app.function
def mirror_frame(plane: dict):
    """(centre, x axis, y axis, normal, half width/height) of a mirror rectangle."""
    R = viser.transforms.SO3(np.asarray(plane["wxyz"], float)).as_matrix()
    return np.asarray(plane["position"], float), R[:, 0], R[:, 1], R[:, 2], np.asarray(plane["size"], float) / 2


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Moves a mirror plane by a rigid 4×4 transform and scales it (alignment and metres from steps 7 and 8).
    """)


@app.function
def transform_plane(plane: dict, T: np.ndarray, scale: float = 1.0) -> dict:
    R = np.asarray(T)[:3, :3] @ viser.transforms.SO3(np.asarray(plane["wxyz"], float)).as_matrix()
    return plane | dict(
        position=(scale * (np.asarray(T)[:3, :3] @ np.asarray(plane["position"], float) + np.asarray(T)[:3, 3])).tolist(),
        wxyz=viser.transforms.SO3.from_matrix(R).wxyz.tolist(),
        size=(scale * np.asarray(plane["size"], float)).tolist(),
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Which cameras look at which points *through* a mirror: the straight line between them crosses the rectangle. A point seen through a mirror is a reflection (a "ghost" behind the glass).
    """)


@app.function
def through_mirror(xyz: np.ndarray, cams: np.ndarray, plane: dict, paired: bool = False) -> np.ndarray:
    """(points × cameras) True where camera and point lie on opposite sides of the mirror's plane and the line
    between them crosses inside the rectangle. `paired`: xyz and cams are matching rows → one value per row."""
    o, u, v, n, half = mirror_frame(plane)
    P, C = np.asarray(xyz, float) - o, np.asarray(cams, float) - o
    if not paired:
        P, C = P[:, None], C[None, :]
    dp, dc = P @ n, C @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = dc / (dc - dp)  # where the line crosses the plane: 0 = camera, 1 = point
    hit = dp * dc < 0
    for axis, h in ((u, half[0]), (v, half[1])):
        pa, ca = P @ axis, C @ axis
        hit &= np.abs(ca + t * (pa - ca)) <= h
    return hit


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The reflection filter for step 9: points that most of the frames observing them see through a mirror, and that lie clearly behind the glass.
    """)


@app.function
def mirror_ghosts(metrics: dict, planes: list, share: float = 0.5, margin: float = 0.03) -> np.ndarray:
    """True for points that ≥ `share` of their observing frames see through one of the mirrors (tracks and camera
    centres from `point_metrics`) and that lie more than `margin` × the mirror's longer side behind the glass (so
    the frame and marks on the glass stay). A real object behind a free-standing mirror, seen from behind it, is kept."""
    ghost = np.zeros(len(metrics["ids"]), bool)
    owner = np.repeat(np.arange(len(ghost)), metrics["track_len"])
    imgs = metrics["track_images"]
    for plane in planes:
        o, _, _, n, half = mirror_frame(plane)
        dp, dc = (metrics["xyz"] - o) @ n, (metrics["cam_pos"] - o) @ n
        dp[np.abs(dp) <= margin * 2 * half.max()] = 0  # on the glass: never a reflection
        pairs = np.flatnonzero(dp[owner] * dc[imgs] < 0)  # only observations from the other side can cross it
        hit = through_mirror(metrics["xyz"][owner[pairs]], metrics["cam_pos"][imgs[pairs]], plane, paired=True)
        ghost |= np.bincount(owner[pairs], hit, minlength=len(ghost)) >= share * metrics["track_len"]
    return ghost


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Turns a mirror's normal towards its reflecting side: the side most of the frames that have the mirror's centre in view are on.
    """)


@app.function
def orient_mirror(plane: dict, rec) -> dict:
    """Votes with every frame whose image contains the rectangle's centre (pinhole projection, distortion ignored:
    only in/out of view matters). Flipping = 180° about the rectangle's own x axis, so it covers the same area."""
    o, _, _, n, _ = mirror_frame(plane)
    votes = 0
    for i in rec.reg_image_ids():
        im = rec.image(i)
        cam = rec.camera(im.camera_id)
        P = im.cam_from_world().matrix()
        pc = P[:, :3] @ o + P[:, 3]
        if pc[2] <= 0:
            continue
        x, y, _ = cam.calibration_matrix() @ (pc / pc[2])
        if 0 <= x < cam.width and 0 <= y < cam.height:
            votes += np.sign((im.projection_center() - o) @ n)
    if votes >= 0:
        return plane
    R = viser.transforms.SO3(np.asarray(plane["wxyz"], float)).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    return plane | dict(wxyz=viser.transforms.SO3.from_matrix(R).wxyz.tolist())


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Fits a mirror rectangle to the wall or frame around it: the 3D points just outside its edge and close to its plane (the glass itself only has the reflections behind it).
    """)


@app.function
def snap_mirror(plane: dict, xyz: np.ndarray, ring: float = 0.3, tol: float = 0.15):
    """Points within `ring` × the longer side outside the edge and within `tol` × it of the plane, then a
    least-squares plane (SVD), refitted twice without outliers (> 2.5 × median distance). Keeps the in-plane
    rotation as close as possible and moves the centre onto the fitted plane. Returns (new plane, points used), or
    (None, points found) with fewer than 12."""
    o, u, v, n, half = mirror_frame(plane)
    L = 2 * half.max()
    q = np.asarray(xyz, float) - o
    a, b, d = np.abs(q @ u), np.abs(q @ v), np.abs(q @ n)
    ring_sel = (a <= half[0] + ring * L) & (b <= half[1] + ring * L) & ~((a < half[0]) & (b < half[1]))
    sel = q[ring_sel & (d <= tol * L)]
    if len(sel) < 12:
        return None, len(sel)
    for _ in range(3):
        c = sel.mean(0)
        nn = np.linalg.svd(sel - c, full_matrices=False)[2][2]
        r = np.abs((sel - c) @ nn)
        keep = r <= max(2.5 * np.median(r), 1e-9)
        if keep.sum() < 12:
            break
        sel = sel[keep]
    nn = nn if nn @ n >= 0 else -nn
    uu = u - (u @ nn) * nn
    uu /= np.linalg.norm(uu)
    R = np.column_stack([uu, np.cross(nn, uu), nn])
    return plane | dict(position=(o + (c @ nn) * nn).tolist(), wxyz=viser.transforms.SO3.from_matrix(R).wxyz.tolist()), len(sel)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Cuts a polygon (camera coordinates) at a plane just in front of the camera, so a mirror reaching behind the camera still projects correctly.
    """)


@app.function
def clip_near(poly: np.ndarray, near: float) -> np.ndarray:
    """Sutherland–Hodgman against z ≥ near."""
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        if a[2] >= near:
            out.append(a)
        if (a[2] >= near) != (b[2] >= near):
            out.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(out).reshape(-1, 3)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The mirror mask of one undistorted frame in COLMAP's mask format (0 = ignore): the outline of every mirror the camera sees from its reflecting side, unless a wall or furniture hides it.
    """)


@app.function
def mirror_mask(planes: list, rec, image, near: float = 1e-3, occluded_share: float = 0.7):
    """Returns (mask or None, names of the mirrors in it). Occlusion check: the frame's own 3D points inside a
    mirror's outline; if ≥ 20 of them and ≥ `occluded_share` lie clearly in front of the glass (< 90 % of its depth
    along their pixel ray), something hides the mirror in this view and it's skipped. Otherwise it's a plain
    outline: a person standing in front of the mirror is masked too."""
    cam = rec.camera(image.camera_id)
    P, K = image.cam_from_world().matrix(), cam.calibration_matrix()
    centre = image.projection_center()
    mask, seen, obs = np.full((cam.height, cam.width), 255, np.uint8), [], None
    for plane in planes:
        o, u, v, n, half = mirror_frame(plane)
        if (centre - o) @ n <= 0:  # behind the glass: sees the mirror's back (or a wall)
            continue
        corners = o + (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half) @ np.stack([u, v])
        c = clip_near(corners @ P[:, :3].T + P[:, 3], near)
        if len(c) < 3:
            continue
        uv = (c @ K.T)[:, :2] / c[:, 2:] - 0.5  # COLMAP's pixel centres sit at +0.5
        one = np.full_like(mask, 255)
        cv2.fillConvexPoly(one, np.round(np.clip(uv, -1e6, 1e6)).astype(np.int32), 0)
        if one.min() == 255:
            continue
        if obs is None:  # the frame's observed 3D points, only once a mirror is in view
            p2 = [(p.xy, p.point3D_id) for p in image.points2D if p.has_point3D()]
            xy = np.array([a for a, _ in p2], float).reshape(-1, 2)
            z = (np.array([rec.points3D[b].xyz for _, b in p2]).reshape(-1, 3) @ P[:, :3].T + P[:, 3])[:, 2]
            obs = xy, z
        xy, z = obs
        px = np.round(xy - 0.5).astype(int)
        ok = (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
        inside = np.zeros(len(xy), bool)
        inside[ok] = one[px[ok, 1], px[ok, 0]] == 0
        if inside.sum() >= 20:
            rays = np.c_[xy[inside], np.ones(inside.sum())] @ np.linalg.inv(K).T  # z = 1
            n_c, o_c = P[:, :3] @ n, P[:, :3] @ o + P[:, 3]
            z_glass = (o_c @ n_c) / (rays @ n_c)
            if np.mean(z[inside] < 0.9 * z_glass) >= occluded_share:
                continue
        np.minimum(mask, one, out=mask)
        seen.append(plane["name"])
    return (mask if seen else None), seen


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The mirror editor in the 3D viewer's side panel: add a rectangle in front of the camera, click one to select it, drag the gizmo to move or turn it, sliders for width and height, **Snap to wall**. Replaces an earlier editor in the same viewer.
    """)


@app.function
def mirror_panel(viewer, planes: list, xyz: np.ndarray, unit: float, unit_label: str, old=None) -> dict:
    """Planes are in the viewer's (model) coordinates; `unit` = model units per slider unit (metres once scaled).
    `state["list"]()` gives them as a plain list. viser calls GUI callbacks synchronously and skips unchanged
    values, so `busy` is enough to keep the editor's own updates from feeding back."""
    if old:
        old["folder"].remove()
        old["gizmo"].remove()
    viewer.scene.remove_by_name("/mirrors")
    viewer.scene.add_frame("/mirrors", show_axes=False)  # parent, so a new editor removes all rectangles at once
    st = {"planes": {}, "selected": None, "busy": False}
    st["gizmo"] = gizmo = viewer.scene.add_transform_controls("/mirror_gizmo", scale=0.4 * unit, depth_test=False,
                                                              visible=False)

    def draw(pid):
        p = st["planes"][pid]
        h = viewer.scene.add_box(
            f"/mirrors/{pid.replace(' ', '_')}", dimensions=(p["size"][0], p["size"][1], 0.005 * unit),
            color=(255, 150, 0) if pid == st["selected"] else (60, 190, 255), opacity=0.45, side="double",
            wxyz=tuple(p["wxyz"]), position=tuple(p["position"]),
        )
        h.on_click(lambda _e: select(pid))

    st["folder"] = viewer.gui.add_folder("Mirror planes (step 8b)")
    with st["folder"]:
        add_btn = viewer.gui.add_button("Add in front of the camera")
        sel_in = viewer.gui.add_dropdown("Selected", ["(none)"])
        size_in = [viewer.gui.add_slider(f"{k} ({unit_label})", 0.05, 4.0, 0.01, d) for k, d in (("Width", 0.6), ("Height", 1.0))]
        snap_btn = viewer.gui.add_button("Snap to wall")
        note = viewer.gui.add_markdown("")
        del_btn = viewer.gui.add_button("Delete selected", color="red")
        viewer.gui.add_markdown("Cover the glass: drag the gizmo onto the mirror, turn it flat against the wall, set "
                                "width and height, then **Snap to wall** fits it to the 3D points around its edge. "
                                "Then press **Save mirrors** in the notebook.")

    def select(pid):
        prev, st["selected"] = st["selected"], pid
        for k in {prev, pid} - {None}:
            if k in st["planes"]:
                draw(k)  # recolour: orange = selected
        st["busy"] = True
        try:
            sel_in.options = ["(none)", *st["planes"]]
            sel_in.value = pid or "(none)"
            if pid:
                p = st["planes"][pid]
                gizmo.position, gizmo.wxyz = tuple(p["position"]), tuple(p["wxyz"])
                for sl, val in zip(size_in, p["size"]):
                    sl.value = float(np.clip(val / unit, 0.05, 4.0))
            gizmo.visible = pid is not None
        finally:
            st["busy"] = False

    def add(position, wxyz, size):
        n = 1 + max([int(k.split()[-1]) for k in st["planes"]] or [0])
        pid = f"mirror {n}"
        st["planes"][pid] = dict(position=[float(x) for x in position], wxyz=[float(x) for x in wxyz],
                                 size=[float(x) for x in size])
        draw(pid)
        return pid

    @add_btn.on_click
    def _(e):
        Rc = viser.transforms.SO3(np.asarray(e.client.camera.wxyz)).as_matrix()  # viser cameras: x right, y down, z ahead
        R = Rc @ np.diag([1.0, -1.0, -1.0])  # facing the camera, upright in the view
        select(add(np.asarray(e.client.camera.position) + 1.5 * unit * Rc[:, 2],
                   viser.transforms.SO3.from_matrix(R).wxyz, (0.6 * unit, 1.0 * unit)))

    @sel_in.on_update
    def _(_e):
        if not st["busy"]:
            select(None if sel_in.value == "(none)" else sel_in.value)

    @gizmo.on_update
    def _(_e):
        pid = st["selected"]
        if pid and not st["busy"]:
            st["planes"][pid]["position"] = [float(x) for x in gizmo.position]
            st["planes"][pid]["wxyz"] = [float(x) for x in gizmo.wxyz]
            draw(pid)

    def resize(k):
        def cb(_e):
            pid = st["selected"]
            if pid and not st["busy"]:
                st["planes"][pid]["size"][k] = float(size_in[k].value) * unit
                draw(pid)
        return cb

    for k, sl in enumerate(size_in):
        sl.on_update(resize(k))

    @snap_btn.on_click
    def _(_e):
        pid = st["selected"]
        if not pid:
            return
        new, count = snap_mirror(st["planes"][pid], xyz)
        if new is None:
            note.content = f"Only {count} 3D points around the edge: move the rectangle onto the wall first."
            return
        st["planes"][pid] = new
        select(pid)
        draw(pid)
        note.content = f"Fitted to {count} points around the edge."

    @del_btn.on_click
    def _(_e):
        pid = st["selected"]
        if pid:
            viewer.scene.remove_by_name(f"/mirrors/{pid.replace(' ', '_')}")
            del st["planes"][pid]
            st["selected"] = None
            select(next(iter(st["planes"]), None))

    for p in planes:
        add(p["position"], p["wxyz"], p["size"])
    select(None)
    st["list"] = lambda: [dict(name=k) | v for k, v in st["planes"].items()]
    return st


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---
    # Pipeline

    The cells above are helper functions. Everything below is the pipeline, one section per step.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Scene and output-folder inputs. Both are kept in the page URL, so they survive reloads.
    """)


@app.cell
def _():
    # The scene and output folder live in the page URL (?scene=…&out=…), so they survive reloads and restarts.
    # Without them, the most recently used scene is picked up again.
    _qp = mo.query_params()
    _root = Path(_qp.get("out") or (mo.notebook_dir() or Path.cwd()).parent / "data")
    _recent = sorted(_root.glob("*/scene.json"), key=lambda p: p.stat().st_mtime)
    _last_scene = json.loads(_recent[-1].read_text()).get("source", "") if _recent else ""
    scene_path_in = mo.ui.text(
        value=_qp.get("scene") or _last_scene,
        label=r"Scene folder: Windows path (C:\Users\…\room) or Linux path",
        placeholder=r"C:\Users\you\Captures\living_room",
        full_width=True,
        on_change=lambda v: _qp.set("scene", v),
    )
    data_root_in = mo.ui.text(
        value=str(_root), label="Output folder (one sub-folder per scene)", full_width=True,
        on_change=lambda v: _qp.set("out", v),
    )
    mo.vstack([
        mo.md(
            "## 1 · Scene\n"
            "One folder per location, one sub-folder per device, any number of captures inside: "
            "videos from different times and/or photos.\n"
            "```\n"
            "living_room/\n"
            "├── s25/        capture1.mp4  capture2.mp4  IMG_0012.jpg …\n"
            "└── pixel/      walk.mp4\n"
            "```\n"
            "Each video becomes its own COLMAP camera; photos are grouped per device and resolution. "
            "All settings below are saved in `data/<scene>/settings.json` and come back after a restart."
        ),
        scene_path_in,
        data_root_in,
    ])
    return data_root_in, scene_path_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Scans the scene folder: every video is a capture, photos are grouped per device and resolution. Shows a table and warnings (HDR, loose or unsupported files).
    """)


@app.cell
def _(scene_path_in):
    mo.stop(not scene_path_in.value.strip(), mo.callout(mo.md("Paste the path of a scene folder above."), kind="info"))
    source_dir = to_linux_path(scene_path_in.value)
    mo.stop(not source_dir.is_dir(), mo.callout(mo.md(f"No folder at `{source_dir}`"), kind="danger"))

    captures = []  # one COLMAP camera each
    _skipped = []
    for _dev in sorted(d for d in source_dir.iterdir() if d.is_dir()):
        _photo_groups = {}
        for _f in sorted(p for p in _dev.rglob("*") if p.is_file()):
            _ext = _f.suffix.lower()
            if _ext in VIDEO_EXTS:
                captures.append(dict(key=f"{_dev.name}/{_f.stem}", device=_dev.name, kind="video", files=[_f]) | probe_video(_f))
            elif _ext in PHOTO_EXTS:
                _ex = read_exif(_f)
                _group = f"{_dev.name}/photos_{_ex['width']}x{_ex['height']}"
                _photo_groups.setdefault(_group, []).append((_f, _ex))
            else:
                _skipped.append(_f)
        for _group, _items in _photo_groups.items():
            captures.append(dict(
                key=_group, device=_dev.name, kind="photos", files=[f for f, _ in _items],
                width=_items[0][1]["width"], height=_items[0][1]["height"], metadata=_items[0][1]["metadata"],
            ))
    _loose = [p for p in source_dir.iterdir() if p.is_file()]
    mo.stop(not captures, mo.callout(mo.md(
        f"No videos or photos found in device sub-folders of `{source_dir}`."
        + (f" {len(_loose)} files sit directly in the scene folder: move them into a device folder." if _loose else "")
    ), kind="danger"))

    _rows, _warnings = [], []
    for _c in captures:
        _m = _c["metadata"]
        _rows.append(dict(
            capture=_c["key"], kind=_c["kind"],
            files=len(_c["files"]), size=f"{_c['width']}×{_c['height']}",
            fps=round(_c["fps"], 2) if _c["kind"] == "video" else "",
            seconds=round(_c["duration"], 1) if _c["kind"] == "video" else "",
            camera=" ".join(str(v) for k, v in _m.items() if k in ("com.android.manufacturer", "com.android.model", "Make", "Model")),
            recorded=_m.get("creation_time") or _m.get("DateTimeOriginal", ""),
        ))
        if _c.get("hdr"):
            _warnings.append(f"`{_c['key']}` is HDR (`{_c['color_transfer']}`): frames may look washed out. Record in SDR for captures (chat §1).")
    if _loose:
        _warnings.append(f"Ignored {len(_loose)} files directly in the scene folder (not in a device folder).")
    if _skipped:
        _warnings.append(f"Ignored {len(_skipped)} unsupported files, e.g. `{_skipped[0].name}` (HEIC photos need converting to JPEG).")
    mo.vstack([
        mo.ui.table(_rows, selection=None),
        mo.accordion({"All metadata": mo.tree({c["key"]: c["metadata"] for c in captures})}),
        *[mo.callout(mo.md(t), kind="warn") for t in _warnings],
    ])
    return captures, source_dir


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Name of this scene's output folder (from the scene folder's name).
    """)


@app.cell
def _(source_dir):
    scene_name_in = mo.ui.text(value=re.sub(r"[^A-Za-z0-9_-]+", "_", source_dir.name), label="Scene name (output folder)")
    scene_name_in
    return (scene_name_in,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Creates `data/<scene>/` and records the scene's captures in `scene.json`.
    """)


@app.cell
def _(captures, data_root_in, scene_name_in, source_dir):
    scene_dir = to_linux_path(data_root_in.value) / scene_name_in.value
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "scene.json").write_text(
        json.dumps({"source": str(source_dir), "captures": captures}, indent=2, default=str)
    )
    mo.md(f"Output folder: `{scene_dir}`")
    return (scene_dir,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Explains step 2 and shows the **Score frames** button.
    """)


@app.cell
def _():
    score_btn = mo.ui.run_button(label="Score frames")
    mo.vstack([
        mo.md(
            "## 2 · Frames\n"
            "Filter first, then sample, in two decoding passes so the blur threshold stays adjustable:\n\n"
            "1. **Score frames**: decode every frame of every video once and keep only a sharpness score "
            "(nothing written but the scores).\n"
            "2. Pick a video and tune its blur filter and sampling rate (each video keeps its own settings). The plot and the preview update live.\n"
            "3. **Write frames**: decode again and write only the sampled frames. Photos are copied as they are."
        ),
        score_btn,
    ])
    return (score_btn,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Scores every video's frames for sharpness when the button is pressed (cached per video), then loads the scores.
    """)


@app.cell
def _(captures, scene_dir, score_btn):
    scores_dir = scene_dir / "scores"
    _videos = [c for c in captures if c["kind"] == "video"]


    def _scores_file(c):
        return scores_dir / f"{c['key'].replace('/', '__')}.json"


    if score_btn.value:
        _todo = [c for c in _videos if not _scores_file(c).exists()]
        _t0 = time.time()
        with mo.status.progress_bar(total=max(1, sum(c["frame_count"] or int(c["duration"] * c["fps"]) for c in _todo)),
                                    title="Scoring frames (pass 1)") as _bar:
            for _c in _todo:
                _bar.update(increment=0, subtitle=_c["key"])
                _res = score_frames(_c["files"][0], on_progress=lambda k: _bar.update(increment=k))
                scores_dir.mkdir(parents=True, exist_ok=True)
                _scores_file(_c).write_text(json.dumps(_res))
        log_step(scene_dir, "score_frames", dict(captures=[c["key"] for c in _todo]),
                 dict(scores_dir=str(scores_dir), seconds=round(time.time() - _t0, 1)))

    _missing = [c["key"] for c in _videos if not _scores_file(c).exists()]
    mo.stop(_missing, mo.callout(mo.md(
        f"Not scored yet: {', '.join(f'`{k}`' for k in _missing)} → press **Score frames**."
    ), kind="info"))
    frame_scores = {c["key"]: json.loads(_scores_file(c).read_text()) for c in _videos}
    mo.md(f"Scores for {len(frame_scores)} video(s), {sum(len(v['scores']) for v in frame_scores.values())} frames in total.")
    return (frame_scores,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Filter sliders for each video (rate, blur threshold, window), restored from saved settings.
    """)


@app.cell
def _(frame_scores, scene_dir):
    # One set of filter settings per video, restored from settings.json.
    _defaults = dict(fps=5, blur_ratio=0.6, window=31)
    _saved = load_settings(scene_dir, "frames")
    filter_settings = mo.ui.dictionary({
        _key: mo.ui.dictionary({
            "fps": mo.ui.slider(1, 30, step=1, value=_s["fps"], show_value=True, label="Frames to keep per second"),
            "blur_ratio": mo.ui.slider(0.0, 1.0, step=0.01, value=_s["blur_ratio"], show_value=True,
                                       label="Blurry if sharpness < this × local median (0 = keep all)"),
            "window": mo.ui.slider(5, 121, step=2, value=_s["window"], show_value=True, label="Local window (video frames)"),
        })
        for _key, _s in ((k, _defaults | _saved.get(k, {})) for k in frame_scores)
    })
    video_pick_in = mo.ui.dropdown(list(frame_scores), value=next(iter(frame_scores), None), label="Video")
    return filter_settings, video_pick_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Applies each video's filter (which frames are blurry, which are kept) and shows the summary table, the sharpness plot and **Write frames**.
    """)


@app.cell
def _(filter_settings, frame_scores, scene_dir, video_pick_in):
    save_settings(scene_dir, "frames", filter_settings.value)
    frame_plan, frame_sharp = {}, {}  # capture → frame indices to write / non-blurry mask
    _rows = []
    for _key, _sc in frame_scores.items():
        _v = filter_settings.value[_key]
        _sharp, _kept = sample_frames(_sc["times"], _sc["scores"], _v["fps"], _v["blur_ratio"], _v["window"])
        frame_plan[_key], frame_sharp[_key] = _kept.tolist(), _sharp
        _ticks = int(np.round(_sc["times"][-1] * _v["fps"])) + 1 if _sc["times"] else 0
        _rows.append(dict(video=_key, per_second=_v["fps"], frames=len(_sc["scores"]), blurry=int((~_sharp).sum()),
                          kept=len(_kept), empty_ticks=_ticks - len(_kept)))
    min_keep_fps = min((v["fps"] for v in filter_settings.value.values()), default=5)

    _key = video_pick_in.value
    _t, _s = np.array(frame_scores[_key]["times"]), np.array(frame_scores[_key]["scores"])
    _sharp, _kept = frame_sharp[_key], np.array(frame_plan[_key], dtype=int)
    _hover = "%{x:.2f} s<br>sharpness %{y:.0f}<extra></extra>"
    _fig = go.Figure([
        go.Scattergl(x=_t, y=_s, mode="lines", line=dict(width=0.6, color="#999"), name="sharpness, every frame",
                     hoverinfo="skip"),
        go.Scattergl(x=_t[~_sharp], y=_s[~_sharp], mode="markers", marker=dict(size=3, color="red"),
                     name=f"blurry ({(~_sharp).sum()})", hovertemplate=_hover),
        go.Scattergl(x=_t[_kept], y=_s[_kept], mode="markers", marker=dict(size=6, color="#2ca02c"),
                     name=f"kept ({len(_kept)})", hovertemplate=_hover),
    ])
    _fig.update_layout(height=240, xaxis_title="seconds", margin=dict(l=10, r=10, t=10, b=10),
                       legend=dict(orientation="h", x=1, xanchor="right", y=1.12))
    _plot = mo.ui.plotly(_fig)

    preview_mode_in = mo.ui.dropdown(["kept frames", "blurry frames", "all frames"], value="kept frames", label="Preview")
    write_btn = mo.ui.run_button(label="Write frames")
    mo.vstack([
        mo.ui.table(_rows, selection=None),
        mo.md("*empty ticks* = 1/N-second slots where every frame was blurry (gaps in coverage)."),
        mo.hstack([video_pick_in, *filter_settings[_key].values()], justify="start", gap=2, wrap=True),
        _plot,
        write_btn,
    ])
    return frame_plan, frame_sharp, min_keep_fps, preview_mode_in, write_btn


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Chooses which frames to preview (kept, blurry or all) and the frame slider.
    """)


@app.cell
def _(frame_plan, frame_scores, frame_sharp, preview_mode_in, video_pick_in):
    _key = video_pick_in.value
    if preview_mode_in.value == "kept frames":
        preview_frames = frame_plan[_key]
    elif preview_mode_in.value == "blurry frames":
        preview_frames = np.flatnonzero(~frame_sharp[_key]).tolist()
    else:
        preview_frames = list(range(len(frame_scores[_key]["scores"])))
    preview_in = mo.ui.slider(
        0, max(0, len(preview_frames) - 1), value=0, full_width=True, show_value=True,
        label=f"{len(preview_frames)} {preview_mode_in.value} in `{_key}`",
    )
    mo.vstack([mo.md("### Preview"), mo.hstack([preview_mode_in], justify="start"), preview_in])
    return preview_frames, preview_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Shows the previewed frame with its time, sharpness and status.
    """)


@app.cell
def _(
    captures,
    frame_plan,
    frame_scores,
    frame_sharp,
    preview_frames,
    preview_in,
    video_pick_in,
):
    _key = video_pick_in.value
    mo.stop(not preview_frames, mo.md("No frames in this set."))
    _i = preview_frames[preview_in.value]
    _video = next(c for c in captures if c["key"] == _key)["files"][0]
    _sc = frame_scores[_key]
    _status = "kept" if _i in set(frame_plan[_key]) else ("sharp, not sampled" if frame_sharp[_key][_i] else "blurry")
    mo.hstack([
        mo.image(jpeg_bytes(read_video_frame(_video, _i)), height=520, rounded=True),
        mo.md(
            f"**frame {_i}** of `{_key}`  \n"
            f"time **{_sc['times'][_i]:.2f} s**  \n"
            f"sharpness **{_sc['scores'][_i]:.0f}**  \n"
            f"status **{_status}**"
        ),
    ], justify="start", gap=2)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Writes the kept frames (and copies photos) into a folder named after the frame selection when **Write frames** is pressed.
    """)


@app.cell
def _(
    captures,
    filter_settings,
    frame_plan,
    frame_scores,
    scene_dir,
    write_btn,
):
    frames_root = scene_dir / "frames" / short_hash(frame_plan)


    def _done(c):
        return (frames_root / c["key"] / "selection.json").exists()


    if write_btn.value:
        _todo = [c for c in captures if not _done(c)]
        _total = sum(len(frame_scores[c["key"]]["scores"]) for c in _todo if c["kind"] == "video")
        _total += sum(len(c["files"]) for c in _todo if c["kind"] == "photos")
        _t0 = time.time()
        with mo.status.progress_bar(total=max(1, _total), title="Writing frames (pass 2)") as _bar:
            for _c in _todo:
                _out = frames_root / _c["key"]
                _tmp = _out.with_name(_out.name + ".partial")
                shutil.rmtree(_tmp, ignore_errors=True)
                _tmp.mkdir(parents=True)
                _bar.update(increment=0, subtitle=_c["key"])
                if _c["kind"] == "video":
                    _sel = write_frames(_c["files"][0], frame_plan[_c["key"]], _tmp, on_progress=lambda k: _bar.update(increment=k))
                else:
                    for _f in _c["files"]:
                        shutil.copy2(_f, _tmp / _f.name)  # keeps EXIF, which COLMAP reads
                        _bar.update(increment=1)
                    _sel = dict(names=[f.name for f in _c["files"]])
                (_tmp / "selection.json").write_text(json.dumps(_sel))
                shutil.rmtree(_out, ignore_errors=True)
                _tmp.rename(_out)
        log_step(scene_dir, "write_frames",
                 dict(filters=filter_settings.value),
                 dict(frames_root=str(frames_root), seconds=round(time.time() - _t0, 1),
                      kept={k: len(v) for k, v in frame_plan.items()}))

    _missing = [c["key"] for c in captures if not _done(c)]
    mo.stop(_missing, mo.callout(mo.md(
        f"Frames for these settings aren't written yet → press **Write frames** ({len(_missing)} capture(s))."
    ), kind="info"))
    _selections = {c["key"]: json.loads((frames_root / c["key"] / "selection.json").read_text()) for c in captures}
    selected_names = sorted(f"{k}/{n}" for k, s in _selections.items() for n in s["names"])
    _warn = [
        f"`{c['key']}`: written frames are {_selections[c['key']]['width']}×{_selections[c['key']]['height']}, "
        f"expected {c['width']}×{c['height']} (rotation not applied?)"
        for c in captures
        if c["kind"] == "video" and (_selections[c["key"]]["width"], _selections[c["key"]]["height"]) != (c["width"], c["height"])
    ]
    mo.vstack([
        mo.md(f"**{len(selected_names)} images** for COLMAP in `{frames_root}`"),
        *[mo.callout(mo.md(t), kind="warn") for t in _warn],
    ])
    return frames_root, selected_names


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 3 controls: camera model, video focal start, SIFT image size, DSP-SIFT, **Extract features**.
    """)


@app.cell
def _(captures, scene_dir):
    _long = max(max(c["width"], c["height"]) for c in captures)
    _s = dict(camera_model="OPENCV", focal_factor=0.0, focal_factors={}, dsp_sift=True, max_image_size=3200) | load_settings(scene_dir, "camera")
    _models = ["OPENCV", "SIMPLE_RADIAL", "RADIAL", "PINHOLE"]
    _sizes = {"3200 px (COLMAP default)": 3200, f"{_long} px (full resolution)": _long}
    camera_model_in = mo.ui.dropdown(
        _models, value=_s["camera_model"] if _s["camera_model"] in _models else "OPENCV", label="Camera model",
    )
    # Start focal per capture folder, × long side; 0 = automatic (videos: COLMAP's 1.2, photos: EXIF).
    focal_in = mo.ui.dictionary({
        c["key"]: mo.ui.number(
            start=0, stop=3, step=0.01,
            value=float(_s["focal_factors"].get(c["key"], _s["focal_factor"] if c["kind"] == "video" else 0.0)),
        )
        for c in captures
    })


    def _exif(c):
        _f35 = c["metadata"].get("FocalLengthIn35mmFilm")
        if c["kind"] != "photos" or not _f35:
            return "—"
        return (f"{float(_f35):g} mm eq. ≈ {float(_f35) / np.hypot(36, 24) * np.hypot(c['width'], c['height']) / max(c['width'], c['height']):.2f}"
                " × long side")


    dsp_in = mo.ui.switch(value=_s["dsp_sift"], label="DSP-SIFT + affine shape (more features on compressed video; CPU, slower)")
    max_size_in = mo.ui.dropdown(
        _sizes, value=next((k for k, v in _sizes.items() if v == _s["max_image_size"]), "3200 px (COLMAP default)"),
        label="Max image size for SIFT",
    )
    features_btn = mo.ui.run_button(label="Extract features")
    mo.vstack([
        mo.md(
            "## 3 · Camera & features\n"
            "COLMAP's `PER_FOLDER` camera mode gives every capture folder its own camera. Set each capture's start "
            "focal length as *factor × long side*. Video frames have no EXIF: 0 = COLMAP's default 1.2, which can be far "
            "off for phone video (chat §1, §4); S25: ≈ 0.67 (1290 px on 1920), ≈ 0.73 with stabilisation (§5–6). "
            "Photos: 0 = their EXIF focal length; a value overrides it. The 35 mm equivalent of each start is listed "
            "below. Different values per capture → features are extracted once per capture folder."
        ),
        mo.md(
            "| capture | kind | size | EXIF focal | start focal (× long side, 0 = auto) |\n|---|---|---|---|---|\n"
            + "\n".join(f"| `{c['key']}` | {c['kind']} | {c['width']}×{c['height']} | {_exif(c)} | {focal_in[c['key']]} |" for c in captures)
        ),
        mo.hstack([camera_model_in, max_size_in], justify="start", gap=2),
        dsp_in, features_btn,
    ])
    return camera_model_in, dsp_in, features_btn, focal_in, max_size_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Collects the feature settings and derives the COLMAP workspace folder from their hash.
    """)


@app.cell
def _(
    camera_model_in,
    captures,
    dsp_in,
    focal_in,
    frames_root,
    max_size_in,
    scene_dir,
    selected_names,
):
    focal_factors = {c["key"]: float(focal_in.value[c["key"]]) for c in captures}  # 0 = automatic
    save_settings(scene_dir, "camera", dict(
        camera_model=camera_model_in.value, focal_factors=focal_factors,
        dsp_sift=dsp_in.value, max_image_size=max_size_in.value,
    ))
    _video_f = {focal_factors[c["key"]] for c in captures if c["kind"] == "video"}
    # One start for all videos and photos on EXIF = one extraction call, with the same settings (and hash) as before.
    _uniform = len(_video_f) <= 1 and not any(focal_factors[c["key"]] for c in captures if c["kind"] == "photos")
    feature_cfg = dict(
        frames=str(frames_root), images=selected_names,
        camera_model=camera_model_in.value, camera_mode="PER_FOLDER",
        default_focal_length_factor=(next(iter(_video_f), 0.0) or 1.2) if _uniform else 1.2,
        dsp_sift=dsp_in.value, max_image_size=max_size_in.value, max_num_features=8192,
    )
    if not _uniform:
        feature_cfg["focal_factors"] = focal_factors  # → one extraction call per capture folder
    workspace = scene_dir / "colmap" / f"{frames_root.name}_{camera_model_in.value}_{short_hash(feature_cfg)}"
    database_path = workspace / "database.db"
    _folders = sorted({n.rsplit("/", 1)[0] for n in selected_names})
    _starts = []
    for _c in captures:
        _f = focal_factors[_c["key"]]
        _f35 = _c["metadata"].get("FocalLengthIn35mmFilm")
        if _c["kind"] == "photos" and not _f:
            _starts.append({"capture": _c["key"], "start focal": "EXIF", "fx (px)": "",
                            "35 mm equivalent (mm)": float(_f35) if _f35 else "?"})
            continue
        _fx = (_f or 1.2) * max(_c["width"], _c["height"])
        _starts.append({
            "capture": _c["key"],
            "start focal": f"{_f or 1.2:g} × long side" + ("" if _f else " (COLMAP default)") + (" (overrides EXIF)" if _c["kind"] == "photos" else ""),
            "fx (px)": round(_fx),
            "35 mm equivalent (mm)": round(equiv_35mm(_fx, _c["width"], _c["height"]), 1),
        })
    mo.vstack([
        mo.md(
            f"""
    | setting | value |
    |---|---|
    | images | {len(selected_names)} in {len(_folders)} capture folders → {len(_folders)} cameras |
    | camera model | `{camera_model_in.value}` |
    | extraction | {"one call" if _uniform else f"one call per capture folder ({len(_folders)})"} |
    | workspace | `{workspace}` |
    """
        ),
        mo.ui.table(_starts, selection=None),
    ])
    return database_path, feature_cfg, focal_factors, workspace


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Extracts SIFT features into the workspace database when the button is pressed, then checks the cameras (one per capture folder) and keypoint counts.
    """)


@app.cell
def _(
    database_path,
    feature_cfg,
    features_btn,
    frames_root,
    scene_dir,
    workspace,
):
    def _n_with_features():
        if not database_path.exists():
            return 0
        return db_query(database_path, "SELECT COUNT(*) FROM keypoints WHERE rows > 0")[0][0]


    if features_btn.value and _n_with_features() < len(feature_cfg["images"]):
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "feature_cfg.json").write_text(json.dumps(feature_cfg, indent=2))

        def _reader(folder, names):
            """COLMAP's reader options apply to a whole extraction call: one call per start focal."""
            _f = feature_cfg.get("focal_factors", {}).get(folder, 0.0)
            _r = pycolmap.ImageReaderOptions(
                camera_model=feature_cfg["camera_model"],
                default_focal_length_factor=_f or feature_cfg["default_focal_length_factor"],
            )
            if _f and folder.rsplit("/", 1)[-1].startswith("photos_"):
                # EXIF wins over the default factor, so an override for photos sets the start camera itself.
                _w, _h = Image.open(frames_root / names[0]).size
                _r.camera_params = ",".join(map(str, pycolmap.Camera.create_from_model_id(
                    0, getattr(pycolmap.CameraModelId, feature_cfg["camera_model"]), _f * max(_w, _h), _w, _h).params))
            return _r


        _groups = {}
        for _n in feature_cfg["images"]:
            _groups.setdefault(_n.rsplit("/", 1)[0] if "focal_factors" in feature_cfg else None, []).append(_n)
        _extraction = pycolmap.FeatureExtractionOptions()
        _extraction.max_image_size = feature_cfg["max_image_size"]
        _extraction.sift.max_num_features = feature_cfg["max_num_features"]
        _extraction.sift.estimate_affine_shape = feature_cfg["dsp_sift"]
        _extraction.sift.domain_size_pooling = feature_cfg["dsp_sift"]
        # DSP-SIFT / affine shape only exist in the CPU extractor (chat §1).
        _device = pycolmap.Device.cpu if feature_cfg["dsp_sift"] else pycolmap.Device.cuda

        _secs = 0.0
        for _k, (_folder, _names) in enumerate(_groups.items()):
            _secs += run_logged(
                lambda: pycolmap.extract_features(
                    database_path, frames_root,
                    image_names=_names,
                    camera_mode=pycolmap.CameraMode.PER_FOLDER,
                    reader_options=_reader(_folder, _names),
                    extraction_options=_extraction,
                    device=_device,
                ),
                workspace / "logs" / ("features.log" if len(_groups) == 1 else f"features_{_k}.log"),
                "Extracting features" + (f" · {_folder}" if _folder else ""),
            )
        log_step(
            scene_dir, "extract_features",
            {k: v for k, v in feature_cfg.items() if k != "images"} | {"n_images": len(feature_cfg["images"])},
            dict(workspace=str(workspace), seconds=round(_secs, 1), n_with_features=_n_with_features()),
        )

    features_ready = _n_with_features()
    mo.stop(
        features_ready == 0,
        mo.callout(mo.md("No features for these settings yet → press **Extract features**."), kind="info"),
    )

    # The camera check from chat §6, per capture folder: one camera each, right size, sensible start values.
    _models = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV"}
    _cams = [
        dict(camera_id=cid, folder=name.rsplit("/", 1)[0], images=n, model=_models.get(m, m), width=w, height=h,
             params=np.frombuffer(p, np.float64).round(1).tolist(), **{"f 35 mm eq.": round(equiv_35mm(np.frombuffer(p, np.float64)[0], w, h), 1)})
        for cid, m, w, h, p, n, name in db_query(
            database_path,
            "SELECT c.camera_id, c.model, c.width, c.height, c.params, COUNT(i.image_id), MIN(i.name) "
            "FROM cameras c JOIN images i USING(camera_id) GROUP BY c.camera_id",
        )
    ]
    _n_folders = len({n.rsplit("/", 1)[0] for n in feature_cfg["images"]})
    _kp = np.array([r[0] for r in db_query(database_path, "SELECT rows FROM keypoints")])
    _fig = go.Figure(go.Histogram(x=_kp, nbinsx=40, marker_color="#4c78a8",
                                  hovertemplate="%{x} keypoints<br>%{y} images<extra></extra>"))
    _fig.update_layout(width=520, height=230, xaxis_title="keypoints per image", bargap=0.05,
                       margin=dict(l=10, r=10, t=10, b=10))
    _plot = mo.ui.plotly(_fig)
    mo.vstack([
        mo.md(f"**{features_ready} images** with features, median **{int(np.median(_kp))}** keypoints"),
        mo.hstack([_plot, mo.ui.table(_cams, selection=None)], justify="start", gap=2),
        mo.callout(mo.md(f"{len(_cams)} cameras for {_n_folders} capture folders: expected one each (chat §6)."), kind="danger")
        if len(_cams) != _n_folders else mo.md(""),
    ])
    return (features_ready,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 4 controls: matcher, overlap, loop detection and vocabulary tree, guided matching, **Match**.
    """)


@app.cell
def _(scene_dir):
    _s = dict(matcher="sequential", overlap=20, quadratic=True, loop=True, vocab=DEFAULT_VOCAB_TREE, guided=True)
    _s |= load_settings(scene_dir, "matching")
    _matchers = {"Sequential + loop detection (video order)": "sequential", "Exhaustive (all pairs; < ~1000 images)": "exhaustive"}
    matcher_in = mo.ui.dropdown(
        _matchers, value=next((k for k, v in _matchers.items() if v == _s["matcher"]), next(iter(_matchers))), label="Matcher",
    )
    overlap_in = mo.ui.slider(5, 60, step=1, value=_s["overlap"], show_value=True, label="Sequential overlap (frames each side)")
    quadratic_in = mo.ui.switch(value=_s["quadratic"], label="Quadratic overlap (also 2, 4, 8, 16… frames apart)")
    loop_in = mo.ui.switch(value=_s["loop"], label="Loop detection (finds the same place in other captures)")
    vocab_in = mo.ui.text(
        value=_s["vocab"], full_width=True,
        label="Vocabulary tree: file path or COLMAP download URI (default: COLMAP's SIFT tree, downloaded and cached on first use)",
    )
    guided_in = mo.ui.switch(value=_s["guided"], label="Guided matching (goes with DSP-SIFT, chat §2)")
    match_btn = mo.ui.run_button(label="Match")
    mo.vstack([
        mo.md(
            "## 4 · Matching\n"
            "Sequential matching links neighbouring frames *within* each video; loop detection retrieves "
            "similar images from anywhere, which is what connects different captures of the same place. "
            "Matches accumulate in the database: running **Exhaustive** afterwards only adds the missing pairs (chat §9)."
        ),
        mo.hstack([matcher_in, overlap_in], justify="start", gap=2),
        quadratic_in, guided_in, loop_in, vocab_in, match_btn,
    ])
    return (
        guided_in,
        loop_in,
        match_btn,
        matcher_in,
        overlap_in,
        quadratic_in,
        vocab_in,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Runs matching when the button is pressed (matches add up in the database), then plots the match graph and where links between frames are weak.
    """)


@app.cell
def _(
    database_path,
    feature_cfg,
    features_ready,
    guided_in,
    loop_in,
    match_btn,
    matcher_in,
    min_keep_fps,
    overlap_in,
    quadratic_in,
    scene_dir,
    vocab_in,
    workspace,
):
    save_settings(scene_dir, "matching", dict(
        matcher=matcher_in.value, overlap=overlap_in.value, quadratic=quadratic_in.value,
        loop=loop_in.value, vocab=vocab_in.value.strip(), guided=guided_in.value,
    ))
    mo.stop(not features_ready)  # waits for step 3
    _match_cfg = dict(matcher=matcher_in.value, guided=guided_in.value)
    if matcher_in.value == "sequential":
        _match_cfg |= dict(
            overlap=overlap_in.value, quadratic=quadratic_in.value,
            loop_detection=loop_in.value, vocab_tree=vocab_in.value.strip() if loop_in.value else "",
        )
    _runs_file = workspace / "match_runs.json"
    match_runs = json.loads(_runs_file.read_text()) if _runs_file.exists() else []

    _n_captures = len({n.rsplit("/", 1)[0] for n in feature_cfg["images"]})
    _vocab = vocab_in.value.strip()
    _vocab_ok = _vocab.startswith(("http://", "https://")) or Path(_vocab).is_file()
    _notes = []
    if matcher_in.value == "sequential":
        if overlap_in.value / min_keep_fps < 2:
            _notes.append(mo.callout(mo.md(
                f"Overlap {overlap_in.value} frames at {min_keep_fps}/s spans only "
                f"**{overlap_in.value / min_keep_fps:.1f} s** of footage: little parallax, the 'far-away cloud' "
                "failure from chat §8. Aim for ≥ 3 s."), kind="warn"))
        if _n_captures > 1 and not loop_in.value:
            _notes.append(mo.callout(mo.md(
                f"{_n_captures} captures but loop detection is off: they will only connect where file names "
                "happen to be adjacent. Turn on loop detection or use Exhaustive."), kind="warn"))
        if loop_in.value and not _vocab_ok:
            _notes.append(mo.callout(mo.md("Vocabulary tree: not a file and not a download URI."), kind="danger"))


    def _n_pairs():
        return db_query(database_path, "SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0")[0][0]


    if match_btn.value and not (matcher_in.value == "sequential" and loop_in.value and not _vocab_ok):
        _matching = pycolmap.FeatureMatchingOptions()
        _matching.guided_matching = guided_in.value
        if matcher_in.value == "sequential":
            _pairing = pycolmap.SequentialPairingOptions()
            _pairing.overlap = overlap_in.value
            _pairing.quadratic_overlap = quadratic_in.value
            _pairing.loop_detection = loop_in.value
            if loop_in.value:
                _pairing.vocab_tree_path = _vocab
            _fn = lambda: pycolmap.match_sequential(
                database_path, matching_options=_matching, pairing_options=_pairing, device=pycolmap.Device.cuda
            )
        else:
            _fn = lambda: pycolmap.match_exhaustive(
                database_path, matching_options=_matching, device=pycolmap.Device.cuda
            )
        _secs = run_logged(
            _fn, workspace / "logs" / f"match_{len(match_runs) + 1}.log", "Matching",
        )
        match_runs = match_runs + [_match_cfg | dict(seconds=round(_secs, 1), verified_pairs=_n_pairs())]
        _runs_file.write_text(json.dumps(match_runs, indent=2))
        log_step(scene_dir, "match", _match_cfg, dict(seconds=round(_secs, 1), verified_pairs=_n_pairs(),
                                                     run_number=len(match_runs)))

    matches_ready = len(match_runs)
    mo.stop(
        not matches_ready,
        mo.vstack(_notes + [mo.callout(mo.md("Not matched yet → press **Match**."), kind="info")]),
    )

    # Match graph + "how many verified pairs link images before i to images after i".
    # Where that curve drops to ~0 the mapper can't bridge the gap and the model splits (chat §9).
    _M, _names = match_matrix(database_path)
    _B = (_M >= 15).astype(np.int64)
    _S = _B.cumsum(0).cumsum(1)
    _n = len(_names)
    _cut = np.array([_S[i, _n - 1] - _S[i, i] for i in range(_n - 1)]) if _n > 1 else np.zeros(0)
    _bounds = [i for i in range(1, _n) if _names[i].rsplit("/", 1)[0] != _names[i - 1].rsplit("/", 1)[0]]
    # The match matrix goes in as one PNG (magma, log scale): a 1000² heatmap as JSON would be ~10 MB.
    _log = np.log1p(_M)
    _png = cv2.applyColorMap((_log / max(_log.max(), 1e-9) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    _png = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", _png)[1].tobytes()).decode()
    _weak = np.flatnonzero(_cut < 5)
    _fig = make_subplots(1, 2, column_widths=[0.38, 0.62], horizontal_spacing=0.06, subplot_titles=(
        "verified inliers (log), image × image; lines = capture boundaries",
        "pairs linking images ≤ i with images > i (hover for the frame)",
    ))
    _fig.add_trace(go.Image(source=_png, hovertemplate="image %{y} × image %{x}<extra></extra>"), row=1, col=1)
    _fig.add_scattergl(y=_cut, mode="lines", line=dict(width=1, color="#4c78a8"), customdata=_names[:-1],
                       hovertemplate="%{customdata}<br>%{y} linking pairs<extra></extra>", name="links",
                       showlegend=False, row=1, col=2)
    _fig.add_scattergl(x=_weak, y=_cut[_weak], mode="markers", marker=dict(size=6, color="red"),
                       customdata=[_names[i] for i in _weak], name=f"weak links ({len(_weak)})",
                       hovertemplate="%{customdata}<br>%{y} linking pairs<extra></extra>", row=1, col=2)
    for _b in _bounds:
        _fig.add_hline(y=_b - 0.5, line=dict(color="white", width=0.5), row=1, col=1)
        _fig.add_vline(x=_b - 0.5, line=dict(color="white", width=0.5), row=1, col=1)
        _fig.add_vline(x=_b - 0.5, line=dict(color="#bbb", width=0.8, dash="dot"), row=1, col=2)
    _fig.update_yaxes(autorange="reversed", scaleanchor="x", row=1, col=1)
    _fig.update_xaxes(title_text="image i (sorted by capture, then time)", row=1, col=2)
    _fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10),
                       legend=dict(orientation="h", x=1, xanchor="right", y=1.08))
    _plot = mo.ui.plotly(_fig)
    mo.vstack(_notes + [
        mo.md(f"**{_n_pairs()} verified pairs** after {matches_ready} matching run(s)"),
        _plot,
        mo.accordion({"Matching runs on this database": mo.ui.table(match_runs, selection=None)}),
    ])
    return match_runs, matches_ready


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 5 controls: mapper, lock intrinsics, accept harder frames, initial angle, max tracks (global mapper), **Map**.
    """)


@app.cell
def _(scene_dir):
    _s = dict(mapper="incremental", lock=False, relaxed=False, init_tri=16, max_tracks=500_000) | load_settings(scene_dir, "mapping")
    _mappers = {"Incremental (COLMAP default)": "incremental", "Global (GLOMAP; chat §3, §9)": "global"}
    mapper_in = mo.ui.dropdown(
        _mappers, value=next((k for k, v in _mappers.items() if v == _s["mapper"]), next(iter(_mappers))), label="Mapper",
    )
    lock_in = mo.ui.switch(value=_s["lock"], label="Lock intrinsics (if fx drifts; chat §3–4)")
    relaxed_in = mo.ui.switch(value=_s["relaxed"], label="Accept harder frames (abs-pose inliers 15 / ratio 0.15, min matches 10; chat §9)")
    init_tri_in = mo.ui.slider(4, 32, step=1, value=_s["init_tri"], show_value=True, label="Initial pair min triangulation angle (°)")
    # Global mapper only: GLOMAP keeps the longest tracks up to this cap for global positioning and BA.
    # Its memory grows with observations; 7133 images x 1.45 M tracks hit 19 GB and were OOM-killed. 0 = no cap.
    max_tracks_in = mo.ui.number(0, 5_000_000, step=50_000, value=_s["max_tracks"], label="Global mapper: max tracks (0 = all)")
    map_btn = mo.ui.run_button(label="Map")
    mo.vstack([
        mo.md("## 5 · Mapping\nLock intrinsics applies to both mappers; harder frames and the initial angle to the incremental one; max tracks to the global one."),
        mapper_in, lock_in, relaxed_in, init_tri_in, max_tracks_in, map_btn,
    ])
    return init_tri_in, lock_in, map_btn, mapper_in, max_tracks_in, relaxed_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Runs the mapper when **Map** is pressed (live snapshots in the viewer for the incremental mapper), saves the models, and loads every model of these settings.
    """)


@app.cell
def _(
    database_path,
    frames_root,
    init_tri_in,
    lock_in,
    map_btn,
    mapper_in,
    match_runs,
    matches_ready,
    max_tracks_in,
    relaxed_in,
    scene_dir,
    viewer,
    workspace,
):
    save_settings(scene_dir, "mapping", dict(
        mapper=mapper_in.value, lock=lock_in.value, relaxed=relaxed_in.value, init_tri=init_tri_in.value,
        max_tracks=int(max_tracks_in.value or 0),
    ))
    mo.stop(not matches_ready)  # waits for step 4
    map_cfg = dict(
        mapper=mapper_in.value, lock_intrinsics=lock_in.value, relaxed=relaxed_in.value,
        init_min_tri_angle=init_tri_in.value, after_match_runs=len(match_runs),
        # Stop each global BA once converged. Default 0 forces 50 iterations x up to 5 refinements,
        # which takes ~hours above 1000 images (COLMAP switches to an iterative solver there).
        global_ba_tol=1e-6,
    )
    # Only in the hash when it applies, so earlier models keep their folders.
    if mapper_in.value == "global" and max_tracks_in.value:
        map_cfg["max_tracks"] = int(max_tracks_in.value)
    sparse_dir = workspace / "sparse" / f"{mapper_in.value}_{short_hash(map_cfg)}"

    if map_btn.value:
        shutil.rmtree(sparse_dir, ignore_errors=True)
        sparse_dir.mkdir(parents=True)
        (sparse_dir / "map_cfg.json").write_text(json.dumps(map_cfg, indent=2))
        _result = {}
        _snapshots = sparse_dir.parent / f"{sparse_dir.name}_snapshots"
        if mapper_in.value == "incremental":
            _opts = pycolmap.IncrementalPipelineOptions()
            _opts.ba_refine_focal_length = not lock_in.value
            _opts.ba_refine_extra_params = not lock_in.value
            _opts.ba_refine_principal_point = False
            _opts.mapper.abs_pose_refine_focal_length = not lock_in.value
            _opts.mapper.abs_pose_refine_extra_params = not lock_in.value
            _opts.mapper.init_min_tri_angle = float(init_tri_in.value)
            _opts.ba_global_function_tolerance = map_cfg["global_ba_tol"]
            if relaxed_in.value:
                _opts.mapper.abs_pose_min_num_inliers = 15
                _opts.mapper.abs_pose_min_inlier_ratio = 0.15
                _opts.min_num_matches = 10
            # Live view: COLMAP writes the growing model every 25 registered frames; watch_snapshots() draws it.
            shutil.rmtree(_snapshots, ignore_errors=True)
            _snapshots.mkdir(parents=True)
            _opts.snapshot_path = _snapshots
            _opts.snapshot_frames_freq = 25
            _fn = lambda: _result.update(pycolmap.incremental_mapping(
                database_path, frames_root, sparse_dir, options=_opts,
            ))
        else:
            _opts = pycolmap.GlobalPipelineOptions()
            _opts.mapper.bundle_adjustment.refine_focal_length = not lock_in.value
            _opts.mapper.bundle_adjustment.refine_extra_params = not lock_in.value
            if map_cfg.get("max_tracks"):
                _opts.mapper.keep_max_num_tracks = map_cfg["max_tracks"]
            # pycolmap-cuda12's Ceres has no CUDA/cuDSS: GPU BA would fall back to CPU anyway (and warn).
            _opts.mapper.global_positioning.use_gpu = False
            _opts.mapper.bundle_adjustment.ceres.use_gpu = False
            _fn = lambda: _result.update(pycolmap.global_mapping(
                database_path, frames_root, sparse_dir, options=_opts,
            ))

        _stop = threading.Event()
        _watcher = threading.Thread(target=watch_snapshots, args=(_snapshots, viewer, _stop), daemon=True)
        if mapper_in.value == "incremental":
            _watcher.start()
            print(f"Live view of the growing model: http://localhost:{viewer.get_port()} (also embedded in step 7)")
        try:
            _secs = run_logged(
                _fn, workspace / "logs" / f"map_{sparse_dir.name}.log", "Mapping",
            )
        finally:
            _stop.set()
            if _watcher.is_alive():
                _watcher.join()
            viewer.scene.remove_by_name("/live/points")
            viewer.scene.remove_by_name("/live/cameras")
            shutil.rmtree(_snapshots, ignore_errors=True)
        for _idx, _rec in _result.items():
            (sparse_dir / str(_idx)).mkdir(exist_ok=True)
            _rec.write(sparse_dir / str(_idx))
        log_step(scene_dir, "map", map_cfg, dict(
            sparse_dir=str(sparse_dir), seconds=round(_secs, 1),
            models={str(k): model_stats(v) for k, v in _result.items()},
        ))

    models = {}
    if sparse_dir.exists():
        for _d in sorted(sparse_dir.iterdir(), key=lambda d: d.name):
            if _d.name.isdigit() and (_d / "images.bin").exists():
                models[int(_d.name)] = pycolmap.Reconstruction(_d)
    mo.stop(not models, mo.callout(mo.md("No model for these settings yet → press **Map**."), kind="info"))
    mo.md(f"**{len(models)} model(s)** in `{sparse_dir}`")
    return map_cfg, models, sparse_dir


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Health checks: split models, registered fraction, focal length vs start, principal point, reprojection error, track length.
    """)


@app.cell
def _(feature_cfg, focal_factors, map_cfg, models, scene_dir, sparse_dir):
    _stats = {m: model_stats(r) for m, r in models.items()}
    _rows = [dict(model=m) | {k: v for k, v in s.items() if k != "cameras"} for m, s in _stats.items()]
    _main_id = max(_stats, key=lambda m: _stats[m]["registered"])
    _main = _stats[_main_id]
    _total = len(feature_cfg["images"])
    _checks = []  # (kind, message)

    if len(models) > 1:
        _checks.append(("warn", f"Split into **{len(models)} models** (chat §9). Try, in order: **Exhaustive** "
                        "matching (no re-extraction), **Accept harder frames**, the **Global** mapper, or more frames "
                        "where the 'links' curve above dips."))
    _frac = _main["registered"] / _total
    _checks.append((
        "success" if _frac > 0.9 else "warn" if _frac > 0.5 else "danger",
        f"Largest model (#{_main_id}) registered **{_main['registered']} / {_total}** images ({_frac:.0%}).",
    ))
    for _cam in _main["cameras"]:
        _is_video = not _cam["folder"].rsplit("/", 1)[-1].startswith("photos_")
        _r = _cam["f_over_long_side"]
        _f0 = focal_factors.get(_cam["folder"], 0.0)
        _mm = f" ({equiv_35mm(_cam['fx'], _cam['width'], _cam['height']):.1f} mm eq.)"
        if _f0:
            _ratio = _r / _f0
            _checks.append((
                "success" if 0.9 <= _ratio <= 1.2 else "warn" if 0.7 <= _ratio <= 1.5 else "danger",
                f"`{_cam['folder']}`: fx = **{_cam['fx']:.0f}** px{_mm} = {_r} × long side, vs start {_f0} "
                f"({_ratio:.2f}×). Way off → turn on **Lock intrinsics** and map again (chat §3–4).",
            ))
        else:
            _checks.append((
                "info",
                f"`{_cam['folder']}`: fx = **{_cam['fx']:.0f}** px{_mm} = {_r} × long side"
                + (" (video, self-calibrated from 1.2). If it barely moved or the scene looks squashed, set a focal start (chat §6)."
                   if _is_video else " (photos, started from EXIF)."),
            ))
        if abs(_cam["cx"] - _cam["width"] / 2) > 0.05 * _cam["width"] or abs(_cam["cy"] - _cam["height"] / 2) > 0.05 * _cam["height"]:
            _checks.append(("danger", f"`{_cam['folder']}`: principal point ({_cam['cx']}, {_cam['cy']}) is far from the "
                            f"image centre ({_cam['width'] / 2:g}, {_cam['height'] / 2:g}) (chat §5)."))
    _checks.append((
        "success" if _main["reproj_px"] < 1 else "warn",
        f"Mean reprojection error **{_main['reproj_px']} px** (healthy: < 1 px).",
    ))
    _checks.append((
        "success" if _main["track_len"] >= 3 else "warn",
        f"Mean track length **{_main['track_len']}** (healthy: > 3).",
    ))
    log_step(scene_dir, "health", dict(sparse_dir=str(sparse_dir), map_cfg=map_cfg),
             dict(models=_stats, checks=[dict(kind=k, text=t) for k, t in _checks]))
    mo.vstack([
        mo.md("## 6 · Health"),
        mo.ui.table(_rows, selection=None),
        mo.md(f"Cameras in model #{_main_id}:"),
        mo.ui.table(_main["cameras"], selection=None),
        *[mo.callout(mo.md(t), kind=k) for k, t in _checks],
    ])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Shows which frames ended up in which model, and thumbnails of unregistered frames.
    """)


@app.cell
def _(frames_root, models, selected_names):
    _member = np.full(len(selected_names), -1)
    _index = {n: i for i, n in enumerate(selected_names)}
    for _mid, _rec in models.items():
        for _iid in _rec.reg_image_ids():
            _i = _index.get(_rec.image(_iid).name)
            if _i is not None:
                _member[_i] = _mid
    unregistered = [selected_names[i] for i in np.flatnonzero(_member < 0)]

    _labels = [f"model {m}" if m >= 0 else "not registered" for m in _member]
    _fig = go.Figure(go.Scattergl(
        x=np.arange(len(_member)), y=np.zeros(len(_member)), mode="markers",
        marker=dict(symbol="line-ns-open", size=28, line=dict(width=2),
                    color=[qualitative.T10[m % 10] if m >= 0 else "lightgray" for m in _member]),
        customdata=np.column_stack([selected_names, _labels]),
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
    ))
    _fig.update_yaxes(visible=False)
    _fig.update_layout(height=130, xaxis_title="frame (colour = model, grey = not registered)",
                       margin=dict(l=10, r=10, t=10, b=10))
    _plot = mo.ui.plotly(_fig)
    _thumbs = [
        mo.vstack([mo.image(jpeg_bytes(read_small(frames_root / n, 200))), mo.md(f"<small>{n}</small>")])
        for n in unregistered[:30]
    ]
    mo.vstack([
        _plot,
        mo.accordion({f"Unregistered frames ({len(unregistered)}, first 30)": mo.hstack(_thumbs, wrap=True, justify="start")})
        if _thumbs else mo.md("All selected frames are registered."),
    ])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 6b: **Try to merge** when mapping produced several models.
    """)


@app.cell
def _(models, sparse_dir):
    merged_dir = sparse_dir.parent / f"{sparse_dir.name}_merged"
    merge_btn = mo.ui.run_button(label="Try to merge", disabled=len(models) < 2)
    mo.vstack([
        mo.md(
            "## 6b · Merge / choose a model\n"
            "COLMAP's Python API has no model merger, so this uses its built-in alternative (chat §10): "
            "map again starting *from the largest model*, with relaxed thresholds, so COLMAP registers the other "
            "models' frames into it. That only works where frames link across the gap (the 'links' curve in step 4)."
        ),
        merge_btn if len(models) > 1 else mo.md("Only one model: nothing to merge."),
    ])
    return merge_btn, merged_dir


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Merges by mapping again from the largest model with relaxed thresholds, then offers every model (and the merged one) in a dropdown.
    """)


@app.cell
def _(
    database_path,
    frames_root,
    merge_btn,
    merged_dir,
    models,
    scene_dir,
    sparse_dir,
    workspace,
):
    if merge_btn.value and len(models) > 1:
        _base = max(models, key=lambda m: models[m].num_reg_images())
        _opts = pycolmap.IncrementalPipelineOptions()
        _opts.multiple_models = False  # only grow the given model
        _opts.min_num_matches = 10
        _opts.mapper.abs_pose_min_num_inliers = 15
        _opts.mapper.abs_pose_min_inlier_ratio = 0.15
        _result = {}
        shutil.rmtree(merged_dir, ignore_errors=True)
        merged_dir.mkdir(parents=True)
        _secs = run_logged(
            lambda: _result.update(pycolmap.incremental_mapping(
                database_path, frames_root, merged_dir, options=_opts, input_path=sparse_dir / str(_base),
            )),
            workspace / "logs" / f"merge_{sparse_dir.name}.log", f"Registering other models' frames into model {_base}",
        )
        if _result:
            _best = max(_result.values(), key=lambda r: r.num_reg_images())
            (merged_dir / "0").mkdir(exist_ok=True)
            _best.write(merged_dir / "0")
        (merged_dir / "merge.json").write_text(json.dumps(dict(base_model=_base)))
        log_step(scene_dir, "merge", dict(sparse_dir=str(sparse_dir), base_model=_base),
                 dict(seconds=round(_secs, 1), registered=_best.num_reg_images() if _result else 0))

    candidate_models = {f"model {m} ({r.num_reg_images()} images)": sparse_dir / str(m) for m, r in models.items()}
    _notes = []
    if (merged_dir / "0" / "images.bin").exists():
        _merged = pycolmap.Reconstruction(merged_dir / "0")
        _base = json.loads((merged_dir / "merge.json").read_text())["base_model"]
        _gain = _merged.num_reg_images() - models[_base].num_reg_images()
        _others = sum(r.num_reg_images() for m, r in models.items() if m != _base)
        candidate_models = {f"merged ({_merged.num_reg_images()} images)": merged_dir / "0"} | candidate_models
        _notes.append(mo.callout(mo.md(
            f"Merge registered **{_gain}** of the **{_others}** frames from the other models into model {_base}."
            + ("" if _gain >= 0.8 * _others else
               " The models don't connect well: pick one below, or add links (Exhaustive matching, loop detection, "
               "more frames where the 'links' curve dips) and map again.")
        ), kind="success" if _gain >= 0.8 * _others else "warn"))

    _paths = {str(p): k for k, p in candidate_models.items()}
    _saved = load_settings(scene_dir, "model").get("path")
    _largest = max(models, key=lambda m: models[m].num_reg_images())
    _default = _paths.get(_saved) or next(
        (k for k in candidate_models if k.startswith("merged")), _paths[str(sparse_dir / str(_largest))]
    )
    model_pick_in = mo.ui.dropdown(list(candidate_models), value=_default, label="Use model")
    mo.vstack([*_notes, model_pick_in])
    return candidate_models, model_pick_in


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 6c controls: how far a frame may jump away from its neighbouring frames, an optional minimum of 3D points, **Drop & re-register**, and whether to use the result.
    """)


@app.cell
def _(candidate_models, model_pick_in, scene_dir):
    _s = dict(max_jump=0.1, min_points=0, use=True) | load_settings(scene_dir, "lost_cams")
    picked_path = candidate_models[model_pick_in.value]
    save_settings(scene_dir, "model", dict(path=str(picked_path)))
    lost_jump_in = mo.ui.number(0.01, 1.0, step=0.01, value=_s["max_jump"],
                                label="Max jump from neighbouring frames (× scene size)")
    lost_points_in = mo.ui.number(0, 100, step=1, value=_s["min_points"],
                                  label="Also drop frames with fewer 3D points than (0 = off)")
    lost_btn = mo.ui.run_button(label="Drop & re-register")
    lost_use_in = mo.ui.switch(value=_s["use"], label="Use the re-registered model (if there is one for these settings)")
    mo.vstack([
        mo.md(
            "## 6c · Lost cameras\n"
            "The global mapper places every frame it can, even one with almost no 3D points; such a frame can land "
            "kilometres away. A video frame counts as **lost** when it is farther than *max jump* from the median "
            "position of its 10 neighbouring frames on each side (photos: farther than that outside the box holding "
            "98 % of the cameras). *Scene size* = the 1st–99th percentile spread of the cameras. "
            "**Drop & re-register** removes the lost frames and lets COLMAP's own image registration (PnP against the "
            "model's points, as `colmap mapper --input_path`) place them again, with all other poses and the "
            "intrinsics fixed; a frame that doesn't get 30 inliers stays out. The step 7 alignment carries over, "
            "because the kept frames don't move. Frames with few points are often correct (plain walls) and still "
            "useful for training, so the point minimum is off by default."
        ),
        lost_jump_in, lost_points_in, mo.hstack([lost_btn, lost_use_in], justify="start", gap=1),
    ])
    return lost_btn, lost_jump_in, lost_points_in, lost_use_in, picked_path


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Finds the lost frames of the chosen model: jump from the neighbouring frames of the same capture, and 3D points per frame.
    """)


@app.cell
def _(lost_jump_in, lost_points_in, picked_path):
    _rec = pycolmap.Reconstruction(picked_path)
    _ids = list(_rec.reg_image_ids())
    _names = [_rec.image(i).name for i in _ids]
    _c = np.array([_rec.image(i).projection_center() for i in _ids])
    _npts = np.array([_rec.image(i).num_points3D for i in _ids])
    _lo, _hi = np.percentile(_c, [1, 99], axis=0)
    _size = float((_hi - _lo).max()) or 1.0
    _K = 10  # neighbouring frames on each side (2 s at 5 fps)
    _jump = np.zeros(len(_ids))
    _by_folder = {}
    for _j, _n in enumerate(_names):
        _by_folder.setdefault(_n.rsplit("/", 1)[0], []).append(_j)
    for _folder, _js in _by_folder.items():
        if _folder.rsplit("/", 1)[-1].startswith("photos_"):  # no order: distance outside the 1–99 % box
            _jump[_js] = np.linalg.norm(np.maximum(0, np.maximum(_lo - _c[_js], _c[_js] - _hi)), axis=1)
            continue
        _js = sorted(_js, key=lambda j: _names[j])
        for _a, _j in enumerate(_js):
            _nb = [_js[b] for b in range(max(0, _a - _K), min(len(_js), _a + _K + 1)) if b != _a]
            if _nb:
                _jump[_j] = np.linalg.norm(_c[_j] - np.median(_c[_nb], axis=0))
    _lost = (_jump > lost_jump_in.value * _size) | (_npts < lost_points_in.value)
    lost_names = sorted(_names[j] for j in np.flatnonzero(_lost))
    lost_cfg = dict(source=str(picked_path), max_jump=float(lost_jump_in.value),
                    min_points=int(lost_points_in.value), window=_K)
    _rows = [dict(frame=_names[j], points_3d=int(_npts[j]), jump=f"{_jump[j] / _size:.2f}")
             for j in sorted(np.flatnonzero(_lost), key=lambda j: -_jump[j])]
    mo.vstack([
        mo.md(f"Scene size **{_size:.2f}** model units; median jump {np.median(_jump) / _size:.3f}. "
              f"**{len(lost_names)} of {len(_ids)}** frames are lost with these settings (largest jump first):"),
        mo.ui.table(_rows, selection=None, page_size=10) if _rows else mo.md("No lost frames."),
    ])
    return lost_cfg, lost_names


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    On **Drop & re-register**: removes the lost frames, re-registers them (and any frame no model has yet) one by one with COLMAP's mapper steps, existing poses fixed, writes `<model>_reloc_<hash>/` and carries the step 7 alignment over. Then picks the model that step 7 uses.
    """)


@app.cell
def _(
    database_path,
    frames_root,
    lost_btn,
    lost_cfg,
    lost_names,
    lost_use_in,
    picked_path,
    scene_dir,
):
    save_settings(scene_dir, "lost_cams", dict(max_jump=lost_cfg["max_jump"], min_points=lost_cfg["min_points"],
                                               use=lost_use_in.value))
    reloc_dir = picked_path.parent / f"{picked_path.name}_reloc_{short_hash(lost_cfg)}"
    if lost_btn.value and lost_names:
        _t0 = time.time()
        _rec = pycolmap.Reconstruction(picked_path)
        _before = {_rec.image(i).name for i in _rec.reg_image_ids()}
        _drop = set(lost_names)
        _lost_ids = [i for i in _rec.reg_image_ids() if _rec.image(i).name in _drop]
        for _i in _lost_ids:
            _rec.deregister_frame(_rec.image(_i).frame_id)
        _opts = pycolmap.IncrementalPipelineOptions()
        _opts.fix_existing_frames = True  # kept frames keep their poses: only the dropped/unregistered ones are placed
        _opts.ba_refine_focal_length = False
        _opts.ba_refine_extra_params = False
        _opts.ba_refine_principal_point = False
        _opts.mapper.abs_pose_refine_focal_length = False
        _opts.mapper.abs_pose_refine_extra_params = False
        _db = pycolmap.Database.open(database_path)
        _cache = pycolmap.DatabaseCache.create(_db, pycolmap.DatabaseCacheOptions(min_num_matches=_opts.min_num_matches))
        _db.close()
        # COLMAP's mapper steps per frame: PnP (>= 30 inliers), triangulate, local BA around it. No structure-less
        # fallback and no full-model retriangulation/global BA (that pass took 19 GB on 7000 frames; this takes ~4 GB).
        _m_opts, _tri, _ba = _opts.get_mapper(), _opts.get_triangulation(), _opts.get_local_bundle_adjustment()
        _mapper = pycolmap.IncrementalMapper(_cache)
        _mapper.begin_reconstruction(_rec)
        _reg0 = set(_rec.reg_image_ids())
        _todo = _lost_ids + [i for i in _cache.images if i not in _reg0 and i not in _lost_ids]
        while _todo:  # repeat: a registered frame adds points that can let its neighbours register
            _got = [i for i in _todo if _mapper.register_next_image(_m_opts, i)]
            for _i in _got:
                _mapper.triangulate_image(_tri, _i)
                _mapper.iterative_local_refinement(_opts.ba_local_max_refinements, _opts.ba_local_max_refinement_change,
                                                   _m_opts, _ba, _tri, _i)
            if not _got:
                break
            _todo = [i for i in _todo if i not in set(_got)]
        _mapper.end_reconstruction(False)  # the model is updated in place
        del _mapper, _cache
        _rec.extract_colors_for_all_images(frames_root)
        shutil.rmtree(reloc_dir, ignore_errors=True)
        reloc_dir.mkdir(parents=True)
        _rec.write(reloc_dir)
        _after = {_rec.image(i).name for i in _rec.reg_image_ids()}
        _summary = dict(dropped=len(lost_names), back=len(_drop & _after), new=len(_after - _before),
                        registered_before=len(_before), registered_after=len(_after), seconds=round(time.time() - _t0, 1))
        (reloc_dir / "reloc.json").write_text(json.dumps(dict(cfg=lost_cfg, result=_summary, lost=lost_names,
                                                              back=sorted(_drop & _after)), indent=2))
        # Kept frames didn't move, so the source's alignment applies unchanged.
        _al = picked_path.parent / f"{picked_path.name}_aligned" / "alignment.json"
        if _al.exists():
            _M = np.array(json.loads(_al.read_text())["new_from_original"])
            _s3 = float(np.cbrt(np.linalg.det(_M[:3, :3])))
            _rec.transform(pycolmap.Sim3d(_s3, pycolmap.Rotation3d(_M[:3, :3] / _s3), _M[:3, 3]))
            _ad = reloc_dir.parent / f"{reloc_dir.name}_aligned"
            shutil.rmtree(_ad, ignore_errors=True)
            _ad.mkdir(parents=True)
            _rec.write(_ad)
            (_ad / "alignment.json").write_text(json.dumps(dict(source=str(reloc_dir), new_from_original=_M.tolist()), indent=2))
        log_step(scene_dir, "lost_cams", lost_cfg, dict(reloc_dir=str(reloc_dir)) | _summary)

    _have = (reloc_dir / "images.bin").exists()
    chosen_path = reloc_dir if (_have and lost_use_in.value) else picked_path
    if _have:
        _r = json.loads((reloc_dir / "reloc.json").read_text())["result"]
        _msg = mo.callout(mo.md(
            f"Dropped **{_r['dropped']}** lost frames; **{_r['back']}** came back through re-registration (PnP-verified)"
            + (f", plus **{_r['new']}** frames no model had" if _r["new"] else "")
            + f". Registered: {_r['registered_before']} → {_r['registered_after']} ({_r['seconds']} s). "
            + f"Step 7 uses **{'the re-registered' if chosen_path == reloc_dir else 'the original'}** model."
        ), kind="success")
    elif not lost_names:
        _msg = mo.md("No lost frames: step 7 uses the chosen model as it is.")
    else:
        _msg = mo.callout(mo.md(f"{len(lost_names)} lost frames → press **Drop & re-register** "
                                "(step 7 uses the original model until then)."), kind="info")
    _msg
    return (chosen_path,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Shows the step 7 alignment buttons.
    """)


@app.cell
def _(chosen_path):
    aligned_dir = chosen_path.parent / f"{chosen_path.name}_aligned"
    align_btn = mo.ui.run_button(label="Apply alignment")
    align_reset_btn = mo.ui.run_button(label="Reset alignment", kind="warn")
    mo.vstack([
        mo.md(
            "## 7 · Orientation & 3D view\n"
            "The gizmo in the viewer is the new origin and axes; **blue (z) = up**. It starts at an automatic guess "
            "(gravity from how the phone was held, origin on the floor below the scene centre). Drag the arrows to move "
            "it, the rings to rotate it, then **Apply alignment** to rewrite the model upright. Applying again refines "
            "it further; **Reset** goes back to COLMAP's original orientation."
        ),
        mo.hstack([align_btn, align_reset_btn], justify="start", gap=1),
    ])
    return align_btn, align_reset_btn, aligned_dir


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Applies or resets the alignment from the viewer's gizmo, then loads the model to show (aligned if available).
    """)


@app.cell
def _(
    align_btn,
    align_reset_btn,
    aligned_dir,
    chosen_path,
    scene_dir,
    viewer_state,
):
    if align_reset_btn.value:
        shutil.rmtree(aligned_dir, ignore_errors=True)
    if align_btn.value and viewer_state.get("gizmo") is not None:
        _g = viewer_state["gizmo"]
        _w, _x, _y, _z = _g.wxyz
        _Rg = pycolmap.Rotation3d(np.array([_x, _y, _z, _w])).matrix()  # gizmo axes in model coordinates
        _new_from_old = pycolmap.Sim3d(1.0, pycolmap.Rotation3d(_Rg.T), -_Rg.T @ np.asarray(_g.position, float))
        _aligned_before = (aligned_dir / "images.bin").exists()
        _rec = pycolmap.Reconstruction(aligned_dir if _aligned_before else chosen_path)
        _rec.transform(_new_from_old)
        _prev = np.array(json.loads((aligned_dir / "alignment.json").read_text())["new_from_original"]) if _aligned_before else np.eye(4)
        _total = np.vstack([_new_from_old.matrix(), [0, 0, 0, 1]]) @ _prev
        aligned_dir.mkdir(parents=True, exist_ok=True)
        _rec.write(aligned_dir)
        (aligned_dir / "alignment.json").write_text(json.dumps(dict(source=str(chosen_path), new_from_original=_total.tolist()), indent=2))
        log_step(scene_dir, "align", dict(source=str(chosen_path)), dict(aligned_dir=str(aligned_dir), new_from_original=_total.tolist()))

    is_aligned = (aligned_dir / "images.bin").exists()
    display_path = aligned_dir if is_aligned else chosen_path
    display_model = pycolmap.Reconstruction(display_path)
    mo.md(f"Showing **{'aligned' if is_aligned else 'original'}** model `{display_path}` ({display_model.num_reg_images()} images).")
    return display_model, display_path, is_aligned


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Remembers the ArUco detections of each frame for this session (shared by steps 7 and 8).
    """)


@app.cell
def _():
    aruco_cache = {}  # (dictionary, frame name) → detect_aruco() output
    return (aruco_cache,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Orientation from tags: explanation and the **Find tags** button.
    """)


@app.cell
def _():
    tags_btn = mo.ui.run_button(label="Find tags")
    mo.vstack([
        mo.md(
            "### Orientation from tags\n"
            "Pick ArUco markers as the origin. **One tag**: the gizmo sits on its centre, x along its top edge "
            "(left → right), y towards its top, **z (up) out of its printed face**. **Several tags**: the gizmo lies on "
            "the plane through all their corners (z on the side their faces point to; tags facing sideways, e.g. on different walls, keep "
            "the current up side), at their average centre, x along "
            "their average top edge. **Find tags** detects the markers in every frame (dictionary from step 8; each "
            "frame only once per session). The gizmo moves as you pick; drag/rotate it further if needed, then "
            "**Apply alignment** above."
        ),
        tags_btn,
    ])
    return (tags_btn,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Detects and triangulates the markers on the shown model (on **Find tags**; afterwards automatically from the remembered detections) and lists them to pick.
    """)


@app.cell
def _(
    aruco_cache,
    aruco_dict_in,
    display_model,
    frames_root,
    scene_dir,
    tags_btn,
):
    _known = all((aruco_dict_in.value, display_model.image(_i).name) in aruco_cache for _i in display_model.reg_image_ids())
    tag_quads, _views = {}, {}
    if tags_btn.value or _known:
        _corners = triangulate_corners(display_model, detect_markers(display_model, frames_root, aruco_dict_in.value, aruco_cache))
        tag_quads = {_m: np.array([_corners[(_m, _k)][0] for _k in range(4)]) for _m in marker_sides(_corners)}
        _views = {_m: min(_corners[(_m, _k)][1] for _k in range(4)) for _m in tag_quads}
    _label = {_m: f"{_m} ({_views[_m]} views)" for _m in tag_quads}
    _saved = [_m for _m in load_settings(scene_dir, "orient_tags").get("ids", []) if _m in tag_quads]
    tag_pick_in = mo.ui.multiselect({_label[_m]: _m for _m in tag_quads}, value=[_label[_m] for _m in _saved], label="Origin tags")
    if tag_quads:
        _out = tag_pick_in
    elif tags_btn.value or _known:
        _out = mo.callout(mo.md(f"No `{aruco_dict_in.value}` marker could be triangulated (each corner needs ≥ 3 frames). Check the dictionary in step 8."), kind="danger")
    else:
        _out = mo.callout(mo.md("Press **Find tags** to list the markers in the model."), kind="info")
    _out
    return tag_pick_in, tag_quads


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Moves the gizmo onto the picked tags (again after every redraw of the 3D view) and outlines them in yellow.
    """)


@app.cell
def _(
    display_model,
    is_aligned,
    scene_dir,
    tag_pick_in,
    tag_quads,
    view_points,
    viewer,
    viewer_state,
):
    if tag_quads:
        save_settings(scene_dir, "orient_tags", dict(ids=tag_pick_in.value))
    view_points  # a redraw resets the gizmo to the automatic guess: put it back on the tags afterwards
    viewer.scene.remove_by_name("/orient_tags")
    _picked = [tag_quads[_m] for _m in tag_pick_in.value]
    _out = None
    if _picked and viewer_state.get("gizmo") is not None:
        _up = np.array([0.0, 0.0, 1.0]) if is_aligned else auto_upright(display_model)[1][:, 2]  # current up guess
        _origin, _R, _off = tag_frame(_picked, up_hint=_up)
        _qx, _qy, _qz, _qw = pycolmap.Rotation3d(_R).quat
        viewer_state["gizmo"].wxyz = (_qw, _qx, _qy, _qz)
        viewer_state["gizmo"].position = tuple(_origin)
        viewer.scene.set_up_direction(tuple(_R[:, 2]))
        viewer.scene.add_line_segments(
            "/orient_tags", np.array([[_q[_k], _q[(_k + 1) % 4]] for _q in _picked for _k in range(4)]),
            colors=(250, 200, 0), thickness=4, thickness_units="screen",
        )
        _side = float(np.mean([np.linalg.norm(_q - np.roll(_q, -1, axis=0), axis=1).mean() for _q in _picked]))
        _rel = _off / _side
        _out = mo.callout(mo.md(
            f"Gizmo moved onto tag{'s' if len(_picked) > 1 else ''} {', '.join(map(str, tag_pick_in.value))} (outlined in yellow)."
            + (f" Farthest corner from their plane: **{_rel:.2f} marker sides**"
               + (" → these tags are not on one plane (e.g. floor and wall), so the plane is a compromise." if _rel > 0.25 else ".")
               if len(_picked) > 1 else "")
            + " Press **Apply alignment** to rewrite the model."
        ), kind="warn" if len(_picked) > 1 and _rel > 0.25 else "success")
    _out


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
    Starts the session's 3D viewer on port 8080. Runs once.
    """)


@app.cell
def _():
    import gc as _gc

    # A rerun of this cell must not leave the old server holding the port (viser would move to the next free one).
    for _old in [o for o in _gc.get_objects() if isinstance(o, viser.ViserServer)]:
        _old.stop()
    # One viewer for the whole session (this cell has no inputs, so it runs once).
    viewer = viser.ViserServer(host="0.0.0.0", port=8080)
    viewer_state = {"handles": [], "frame_panel": None, "gizmo": None}
    # First person or orbit (switch below); a newly opened tab gets the current mode. `eye` follows the model's size.
    camera_mode = {"first_person": True, "eye": 0.05}
    viewer.on_client_connect(lambda c: set_camera_mode(c, camera_mode["first_person"], camera_mode["eye"]))
    return camera_mode, viewer, viewer_state


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Camera size, thumbnail and camera-mode switches for the 3D view.
    """)


@app.cell
def _():
    frustum_scale_in = mo.ui.slider(0.005, 0.1, step=0.005, value=0.02, show_value=True, label="Camera size")
    show_images_in = mo.ui.switch(value=False, label="Frame thumbnails on cameras")
    first_person_in = mo.ui.switch(value=True, label="First-person camera (drag = look around, WASD/QE = move)")
    mo.hstack([frustum_scale_in, show_images_in, first_person_in], justify="start", gap=2)
    return first_person_in, frustum_scale_in, show_images_in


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
    Draws the model in the viewer: points, cameras (click one to see its frame), the alignment gizmo, and a floor grid once aligned.
    """)


@app.cell
def _(
    camera_mode,
    display_model,
    frames_root,
    frustum_scale_in,
    is_aligned,
    show_images_in,
    viewer,
    viewer_state,
):
    for _h in viewer_state["handles"]:
        _h.remove()
    viewer_state["handles"].clear()
    if viewer_state["frame_panel"] is None:
        viewer_state["frame_panel"] = viewer.gui.add_image(np.zeros((64, 64, 3), np.uint8), label="clicked frame")


    def _show_frame(name):
        viewer_state["frame_panel"].image = read_small(frames_root / name, 480)


    _rec = display_model
    _images = [_rec.image(i) for i in _rec.reg_image_ids()]
    _centers = np.array([im.projection_center() for im in _images])
    # 1st-99th percentile: a few cameras the mapper puts kilometres away must not set the size
    _extent = float(np.ptp(np.percentile(_centers, [1, 99], axis=0), axis=0).max()) or 1.0
    camera_mode["eye"] = 0.01 * _extent  # first-person look-at distance, in model units
    _add = viewer_state["handles"].append

    # Up direction, gizmo start and floor grid
    if is_aligned:
        _origin, _R = np.zeros(3), np.eye(3)
        _add(viewer.scene.add_grid("/floor", width=4 * _extent, height=4 * _extent, plane="xy",
                                   cell_size=_extent / 20, section_size=_extent / 4))
    else:
        _origin, _R = auto_upright(_rec)
    viewer.scene.set_up_direction(tuple(_R[:, 2]))
    _qx, _qy, _qz, _qw = pycolmap.Rotation3d(_R).quat
    viewer_state["gizmo"] = viewer.scene.add_transform_controls(
        "/gizmo", scale=0.3 * _extent, wxyz=(_qw, _qx, _qy, _qz), position=tuple(_origin),
    )
    _add(viewer_state["gizmo"])

    _pts = list(_rec.points3D.values())
    view_points = None  # the model's point cloud; step 9 hides it to show the cleaned model
    if _pts:
        view_points = viewer.scene.add_point_cloud(
            "/points",
            points=np.array([p.xyz for p in _pts], np.float32),
            colors=np.array([p.color for p in _pts], np.uint8),
            point_size=_extent * 0.002,
        )
        _add(view_points)
    for _im in _images:
        _cam = _rec.camera(_im.camera_id)
        _wfc = _im.cam_from_world().inverse()  # camera → world: what a viewer draws (chat §4)
        _x, _y, _z, _w = _wfc.rotation.quat  # pycolmap is xyzw, viser wants wxyz
        _frustum = viewer.scene.add_camera_frustum(
            f"/cams/{_im.name}",
            fov=float(2 * np.arctan2(_cam.height / 2, _cam.calibration_matrix()[1, 1])),
            aspect=_cam.width / _cam.height,
            scale=frustum_scale_in.value * _extent,
            color=(40, 110, 220),
            wxyz=(_w, _x, _y, _z),
            position=_wfc.translation,
            image=read_small(frames_root / _im.name, 96) if show_images_in.value else None,
        )
        _frustum.on_click(lambda _event, _n=_im.name: _show_frame(_n))
        _add(_frustum)

    _port = viewer.get_port()
    mo.vstack([
        mo.Html(f'<iframe src="http://localhost:{_port}" style="width:100%;height:680px;border:0;border-radius:8px"></iframe>'),
        mo.md(f"Full screen: <http://localhost:{_port}> · click a camera to see its frame in the viewer's side panel."),
    ])
    return (view_points,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 8 controls: marker dictionary, printed marker size, **Detect markers & scale**.
    """)


@app.cell
def _(scene_dir):
    _s = dict(dictionary="DICT_6X6_250", size_mm=70.0) | load_settings(scene_dir, "scale")
    aruco_dict_in = mo.ui.dropdown(
        sorted(n for n in dir(cv2.aruco) if n.startswith("DICT_")), value=_s["dictionary"], label="Marker dictionary",
    )
    marker_mm_in = mo.ui.number(start=1, stop=5000, step=0.5, value=_s["size_mm"], label="Marker side (mm, outer black square)")
    scale_btn = mo.ui.run_button(label="Detect markers & scale")
    mo.vstack([
        mo.md(
            "## 8 · Scale from ArUco markers\n"
            "Finds ArUco markers in every registered frame, triangulates each corner from all frames that see it "
            "(COLMAP's RANSAC triangulation), and scales the model so the **average measured marker side** equals "
            "the printed size. The model is then in metres. No markers in the scene? Skip this: undistort then "
            "uses the unscaled model."
        ),
        mo.hstack([aruco_dict_in, marker_mm_in], justify="start", gap=2),
        scale_btn,
    ])
    return aruco_dict_in, marker_mm_in, scale_btn


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Detects markers in every registered frame, triangulates their corners, scales the model so the average marker side matches the printed size, and saves it as `…_scaled`. Shows each marker's measured sides and outlines the markers in the viewer.
    """)


@app.cell
def _(
    aruco_cache,
    aruco_dict_in,
    display_model,
    display_path,
    frames_root,
    marker_mm_in,
    scale_btn,
    scene_dir,
    viewer,
):
    save_settings(scene_dir, "scale", dict(dictionary=aruco_dict_in.value, size_mm=float(marker_mm_in.value)))
    scaled_dir = display_path.parent / f"{display_path.name}_scaled"
    _source = dict(path=str(display_path), mtime=(display_path / "images.bin").stat().st_mtime)

    if scale_btn.value:
        _t0 = time.time()
        _dets = detect_markers(display_model, frames_root, aruco_dict_in.value, aruco_cache)
        _corners = triangulate_corners(display_model, _dets)
        _sides = marker_sides(_corners)
        mo.stop(not _sides, mo.callout(mo.md(
            f"No `{aruco_dict_in.value}` marker could be triangulated (markers found in {len(_dets)} frames; "
            "each corner needs ≥ 3 frames). Check the dictionary."
        ), kind="danger"))
        _scale = float(marker_mm_in.value) / 1000 / float(np.mean(np.concatenate(list(_sides.values()))))
        _rec = pycolmap.Reconstruction(display_path)
        _rec.transform(pycolmap.Sim3d(_scale, pycolmap.Rotation3d(), np.zeros(3)))
        scaled_dir.mkdir(parents=True, exist_ok=True)
        _rec.write(scaled_dir)
        _markers = {
            str(m): dict(
                views=min(_corners[(m, k)][1] for k in range(4)),
                sides_mm=(s * _scale * 1000).round(1).tolist(),
                corners=[(_corners[(m, k)][0] * _scale).tolist() for k in range(4)],
            )
            for m, s in _sides.items()
        }
        (scaled_dir / "scale.json").write_text(json.dumps(dict(
            source=_source, dictionary=aruco_dict_in.value, size_mm=float(marker_mm_in.value),
            metres_per_unit=_scale, frames_with_markers=len(_dets), markers=_markers,
        ), indent=2))
        log_step(scene_dir, "scale",
                 dict(model=str(display_path), dictionary=aruco_dict_in.value, size_mm=float(marker_mm_in.value)),
                 dict(scaled_dir=str(scaled_dir), metres_per_unit=_scale, markers=len(_sides),
                      frames_with_markers=len(_dets), seconds=round(time.time() - _t0, 1)))

    _info = json.loads((scaled_dir / "scale.json").read_text()) if (scaled_dir / "scale.json").exists() else None
    is_scaled = _info is not None and _info["source"] == _source
    train_path = scaled_dir if is_scaled else display_path
    if not is_scaled:
        viewer.scene.remove_by_name("/markers")
        _out = mo.callout(mo.md(
            "Not scaled → press **Detect markers & scale**, or skip it (undistort then uses the unscaled model)."
            + (" The model changed since the last scaling (e.g. re-aligned), so it needs scaling again." if _info else "")
        ), kind="info")
    else:
        _rows = [
            dict(marker=int(m), views=v["views"], **{f"side {k + 1} (mm)": s for k, s in enumerate(v["sides_mm"])},
                 mean_mm=round(float(np.mean(v["sides_mm"])), 1))
            for m, v in _info["markers"].items()
        ]
        _all = np.concatenate([v["sides_mm"] for v in _info["markers"].values()])
        _spread = float(np.std(_all) / _info["size_mm"])
        # Marker outlines in the viewer, which shows the unscaled model.
        _segs = np.array([
            [_c[k], _c[(k + 1) % 4]]
            for v in _info["markers"].values()
            for _c in [np.array(v["corners"]) / _info["metres_per_unit"]]
            for k in range(4)
        ])
        viewer.scene.add_line_segments("/markers", _segs, colors=(230, 40, 40), thickness=3, thickness_units="screen")
        _out = mo.vstack([
            mo.callout(mo.md(
                f"Scaled by **{_info['metres_per_unit']:.4f} m per model unit** from {len(_rows)} markers "
                f"(seen in {_info['frames_with_markers']} frames): the model is now in metres → `{scaled_dir}`.  \n"
                f"Measured sides after scaling: {_all.min():.1f}–{_all.max():.1f} mm, spread ±{_spread:.1%}. "
                f"Each marker's sides should be close to {_info['size_mm']:g} mm; one far off = a misdetection or a "
                "curled print."
            ), kind="success" if _spread < 0.03 else "warn"),
            mo.ui.table(_rows, selection=None),
            mo.md("Markers are outlined in red in the 3D view above."),
        ])
    _out
    return is_scaled, train_path


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 8b: opens the mirror editor in the 3D viewer with the planes saved for this model. They are stored in the model's original COLMAP coordinates (shared with its re-registered version), so re-aligning keeps them in place.
    """)


@app.cell
def _(
    aligned_dir,
    chosen_path,
    display_model,
    is_aligned,
    is_scaled,
    scene_dir,
    train_path,
    viewer,
    viewer_state,
):
    mirror_key = re.sub(r"_reloc_[0-9a-f]+$", "", str(chosen_path))  # re-registration keeps the coordinates
    mirror_T = (np.array(json.loads((aligned_dir / "alignment.json").read_text())["new_from_original"])
                if is_aligned else np.eye(4))  # original → shown model
    mirror_mpu = json.loads((train_path / "scale.json").read_text())["metres_per_unit"] if is_scaled else None
    _centers = np.array([display_model.image(_i).projection_center() for _i in display_model.reg_image_ids()])
    _extent = float(np.ptp(np.percentile(_centers, [1, 99], axis=0), axis=0).max()) or 1.0
    _unit, _label = (1 / mirror_mpu, "m") if mirror_mpu else (_extent / 10, "× scene/10")  # the viewer shows the unscaled model
    mirror_editor = mirror_panel(
        viewer, [transform_plane(_p, mirror_T) for _p in load_settings(scene_dir, "mirrors").get(mirror_key, [])],
        np.array([_p.xyz for _p in display_model.points3D.values()]).reshape(-1, 3), _unit, _label,
        old=viewer_state.get("mirrors"),
    )
    viewer_state["mirrors"] = mirror_editor
    return mirror_T, mirror_editor, mirror_key, mirror_mpu


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 8b controls: what mirror planes are for and the **Save mirrors** button.
    """)


@app.cell
def _(mirror_editor):
    mirror_editor  # a new editor (model redrawn) resets the button
    mirror_save_btn = mo.ui.run_button(label="Save mirrors")
    mo.vstack([
        mo.md(
            "## 8b · Mirror planes\n"
            "Mirrors (and other flat, shiny surfaces: glass doors, a TV screen) fool every step: COLMAP and "
            "PatchMatch see the reflected room as real geometry **behind** the glass, and gsplat grows splats there "
            "to imitate the reflection. Mark each mirror with a rectangle in the 3D viewer's side panel "
            "(**Mirror planes**: add, move/turn with the gizmo, width/height, **Snap to wall**), then **Save "
            "mirrors**. Which side reflects is worked out from the cameras.\n\n"
            "Then step 9 can remove the sparse points seen through a mirror, step 10 writes **mirror masks** that "
            "notebook 02 leaves out of stereo fusion and prompted depth, and notebook 03 either masks those pixels "
            "or keeps splats out from behind the glass."
        ),
        mirror_save_btn,
    ])
    return (mirror_save_btn,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    On **Save mirrors**: turns each plane's normal to its reflecting side and saves them (settings `mirrors`, per model). Gives the saved planes in step 8's coordinates (metres once scaled), which steps 9 and 10 use.
    """)


@app.cell
def _(
    display_model,
    mirror_T,
    mirror_editor,
    mirror_key,
    mirror_mpu,
    mirror_save_btn,
    scene_dir,
):
    if mirror_save_btn.value:
        _planes = [orient_mirror(_p, display_model) for _p in mirror_editor["list"]()]
        save_settings(scene_dir, "mirrors", load_settings(scene_dir, "mirrors")
                      | {mirror_key: [transform_plane(_p, np.linalg.inv(mirror_T)) for _p in _planes]})
        log_step(scene_dir, "mirrors", dict(model=mirror_key), dict(planes=_planes))
    mirror_planes = [transform_plane(_p, mirror_T, mirror_mpu or 1.0)
                     for _p in load_settings(scene_dir, "mirrors").get(mirror_key, [])]
    _u = "m" if mirror_mpu else "units"
    mo.callout(mo.md(
        f"**{len(mirror_planes)} mirror plane{'s' * (len(mirror_planes) != 1)} saved**: "
        + ", ".join(f"{_p['name']} ({_p['size'][0]:.2f} × {_p['size'][1]:.2f} {_u})" for _p in mirror_planes)
        + ". Steps 9 and 10 use them; after changes in the viewer press **Save mirrors** again."
        if mirror_planes else "No mirror planes saved for this model (optional)."
    ), kind="success" if mirror_planes else "info")
    return (mirror_planes,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Loads the model from step 8 (scaled if available) and measures all its points (about 10 s).
    """)


@app.cell
def _(is_scaled, train_path):
    with mo.status.spinner(title="Measuring every 3D point (error, frames, angle, position)"):
        prune_metrics = point_metrics(pycolmap.Reconstruction(train_path))
    prune_unit = "m" if is_scaled else "model units"
    return prune_metrics, prune_unit


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 9 controls: a switch and sliders per filter, what the 3D view shows (original with removed points in red, the cleaned model, or only the removed points), and **Apply pruning**.
    """)


@app.cell
def _(mirror_planes, prune_unit, scene_dir):
    _s = dict(quality=True, max_err=3.0, min_track=3, min_angle=2.0, crop=True, crop_margin=1.0,
              sor=True, sor_k=16, sor_std=2.0, mirror_switch=True) | load_settings(scene_dir, "prune")
    prune_quality_in = mo.ui.switch(value=_s["quality"], label="**COLMAP quality filters**")
    prune_err_in = mo.ui.slider(0.5, 8.0, step=0.25, value=_s["max_err"], show_value=True, debounce=True,
                                label="Max reprojection error (px)")
    prune_track_in = mo.ui.slider(2, 15, step=1, value=_s["min_track"], show_value=True, debounce=True,
                                  label="Min frames that see the point")
    prune_angle_in = mo.ui.slider(0.0, 10.0, step=0.25, value=_s["min_angle"], show_value=True, debounce=True,
                                  label="Min triangulation angle (°)")
    prune_crop_in = mo.ui.switch(value=_s["crop"], label="**Crop to the camera area**")
    prune_margin_in = mo.ui.slider(0.0, 5.0, step=0.1, value=_s["crop_margin"], show_value=True, debounce=True,
                                   label=f"Max distance outside the camera box ({prune_unit})")
    prune_sor_in = mo.ui.switch(value=_s["sor"], label="**Statistical outlier removal**")
    prune_k_in = mo.ui.slider(4, 64, step=4, value=_s["sor_k"], show_value=True, debounce=True, label="Neighbours (k)")
    prune_std_in = mo.ui.slider(0.5, 6.0, step=0.25, value=_s["sor_std"], show_value=True, debounce=True,
                                label="Remove if neighbour distance > mean + N × std")
    prune_mirror_in = mo.ui.switch(value=_s["mirror_switch"], disabled=not mirror_planes,
                                   label=f"**Reflections** (points seen through the {len(mirror_planes)} mirror planes of step 8b)")
    prune_view_in = mo.ui.radio(
        ["Original, removed points in red", "Cleaned model only", "Removed points only"],
        value="Original, removed points in red", label="3D view shows", inline=True,
    )
    prune_btn = mo.ui.run_button(label="Apply pruning")
    mo.vstack([
        mo.md(
            "## 9 · Prune floating points\n"
            "Three kinds of filters; switch them on and off and move the sliders. The 3D view above updates live: "
            "the removed points in red, the **cleaned model** on its own, or only what gets removed (choose "
            "below). Nothing changes on disk until **Apply pruning**.\n\n"
            "- **COLMAP quality filters**: badly measured points: large reprojection error, seen by too few frames, "
            "or triangulated from nearly parallel rays (depth smears).\n"
            "- **Crop**: points far outside the area the cameras covered (through windows, mismatches).\n"
            "- **Statistical outlier removal**: isolated points floating in mid-air, far from their neighbours.\n"
            "- **Reflections**: points that most of the frames seeing them see through a mirror (step 8b)."
        ),
        mo.hstack([prune_quality_in, prune_err_in, prune_track_in, prune_angle_in], justify="start", gap=2, wrap=True),
        mo.hstack([prune_crop_in, prune_margin_in], justify="start", gap=2, wrap=True),
        mo.hstack([prune_sor_in, prune_k_in, prune_std_in], justify="start", gap=2, wrap=True),
        prune_mirror_in,
        prune_view_in,
        prune_btn,
    ])
    return (
        prune_angle_in,
        prune_btn,
        prune_crop_in,
        prune_err_in,
        prune_k_in,
        prune_margin_in,
        prune_mirror_in,
        prune_quality_in,
        prune_sor_in,
        prune_std_in,
        prune_track_in,
        prune_view_in,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Nearest-neighbour distances for the statistical filter; recomputed only when k changes.
    """)


@app.cell
def _(prune_k_in, prune_metrics):
    with mo.status.spinner(title="Nearest-neighbour distances"):
        prune_knn = knn_mean_distance(prune_metrics["xyz"], prune_k_in.value)
    return (prune_knn,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Finds the sparse points seen through the mirror planes of step 8b (reflections); recomputed only when the planes change.
    """)


@app.cell
def _(mirror_planes, prune_metrics):
    with mo.status.spinner(title="Checking which points are seen through a mirror"):
        prune_ghost = mirror_ghosts(prune_metrics, mirror_planes) if mirror_planes else None
    return (prune_ghost,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Combines the switched-on filters into one removal mask, counts what each removes, and updates the 3D view to match the view choice. Updates live with the sliders.
    """)


@app.cell
def _(
    is_scaled,
    mirror_planes,
    prune_angle_in,
    prune_crop_in,
    prune_err_in,
    prune_ghost,
    prune_k_in,
    prune_knn,
    prune_margin_in,
    prune_metrics,
    prune_mirror_in,
    prune_quality_in,
    prune_sor_in,
    prune_std_in,
    prune_track_in,
    prune_view_in,
    scene_dir,
    train_path,
    view_points,
    viewer,
):
    prune_cfg = dict(
        quality=prune_quality_in.value, max_err=prune_err_in.value, min_track=prune_track_in.value,
        min_angle=prune_angle_in.value, crop=prune_crop_in.value, crop_margin=prune_margin_in.value,
        sor=prune_sor_in.value, sor_k=prune_k_in.value, sor_std=prune_std_in.value,
    )
    _use_mirrors = bool(mirror_planes) and prune_mirror_in.value
    save_settings(scene_dir, "prune", prune_cfg | dict(mirror_switch=prune_mirror_in.value))
    if _use_mirrors:  # only then, so earlier prunes without mirrors still match their settings
        prune_cfg |= dict(mirrors=short_hash(mirror_planes))
    _m = prune_metrics
    _filters = {}
    if prune_quality_in.value:
        _filters["reprojection error"] = _m["error"] > prune_err_in.value
        _filters["too few frames"] = _m["track_len"] < prune_track_in.value
        _filters["small triangulation angle"] = _m["tri_angle"] < prune_angle_in.value
    if prune_crop_in.value:
        _filters["outside the camera area"] = _m["outside"] > prune_margin_in.value
    if prune_sor_in.value:
        _filters["isolated (statistical)"] = prune_knn > prune_knn.mean() + prune_std_in.value * prune_knn.std()
    if _use_mirrors:
        _filters["seen through a mirror"] = prune_ghost
    _n = len(_m["ids"])
    prune_remove = np.logical_or.reduce(list(_filters.values())) if _filters else np.zeros(_n, bool)

    # Red preview in the viewer, which shows the step-7 model (unscaled): undo the scale for drawing.
    _to_view = 1.0 / json.loads((train_path / "scale.json").read_text())["metres_per_unit"] if is_scaled else 1.0
    _size = view_points.point_size if view_points is not None else 0.01
    _mode = prune_view_in.value
    if view_points is not None:
        view_points.visible = _mode.startswith("Original")
    if _mode == "Cleaned model only":
        viewer.scene.add_point_cloud("/prune_kept", _m["xyz"][~prune_remove] * _to_view,
                                     colors=_m["rgb"][~prune_remove], point_size=_size)
    else:
        viewer.scene.remove_by_name("/prune_kept")
    if _mode != "Cleaned model only" and prune_remove.any():
        viewer.scene.add_point_cloud("/prune_removed", _m["xyz"][prune_remove] * _to_view,
                                     colors=(255, 30, 30), point_size=1.5 * _size)
    else:
        viewer.scene.remove_by_name("/prune_removed")

    _rows = [dict(filter=k, removes=int(v.sum()), share=f"{v.mean():.1%}") for k, v in _filters.items()]
    mo.vstack([
        mo.ui.table(_rows, selection=None) if _rows else mo.md("All filters are off."),
        mo.md(f"Together: removing **{int(prune_remove.sum()):,} of {_n:,}** points ({prune_remove.mean():.1%}), "
              f"keeping {int((~prune_remove).sum()):,}. 3D view above: *{_mode.lower()}*."),
    ])
    return prune_cfg, prune_remove


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Deletes the marked points and saves the model as `…_pruned` when **Apply pruning** is pressed; undistort uses this model.
    """)


@app.cell(hide_code=True)
def _(
    prune_btn,
    prune_cfg,
    prune_metrics,
    prune_remove,
    scene_dir,
    train_path,
):
    pruned_dir = train_path.parent / f"{train_path.name}_pruned"
    _source = dict(path=str(train_path), mtime=(train_path / "images.bin").stat().st_mtime)

    if prune_btn.value:
        _rec = pycolmap.Reconstruction(train_path)
        for _pid in prune_metrics["ids"][prune_remove]:
            _rec.delete_point3D(int(_pid))
        pruned_dir.mkdir(parents=True, exist_ok=True)
        _rec.write(pruned_dir)
        _res = dict(removed=int(prune_remove.sum()), kept=int((~prune_remove).sum()))
        (pruned_dir / "prune.json").write_text(json.dumps(dict(source=_source, cfg=prune_cfg) | _res, indent=2))
        log_step(scene_dir, "prune", prune_cfg | dict(model=str(train_path)), dict(pruned_dir=str(pruned_dir)) | _res)

    _info = json.loads((pruned_dir / "prune.json").read_text()) if (pruned_dir / "prune.json").exists() else None
    is_pruned = _info is not None and _info["source"] == _source
    final_path = pruned_dir if is_pruned else train_path
    if is_pruned:
        _out = mo.callout(mo.md(
            f"Pruned model: removed **{_info['removed']:,}**, kept **{_info['kept']:,}** points → `{pruned_dir}`. "
            "Undistort uses it."
            + ("" if _info["cfg"] == prune_cfg else "  \nThe settings above changed since: press **Apply pruning** again to use them.")
        ), kind="success" if _info["cfg"] == prune_cfg else "warn")
    else:
        _out = mo.callout(mo.md(
            "Not pruned → press **Apply pruning**, or skip it (undistort then uses the model from step 8)."
            + (" The model changed since the last pruning (re-aligned or re-scaled), so it needs applying again." if _info else "")
        ), kind="info")
    _out
    return final_path, is_pruned


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Step 10: the **Undistort for gsplat** button.
    """)


@app.cell
def _(is_aligned, is_pruned, is_scaled):
    undistort_btn = mo.ui.run_button(label="Undistort for gsplat")
    mo.vstack([
        mo.md(
            "## 10 · Undistort\nProduces PINHOLE images + `sparse/0`, the layout gsplat expects (chat §8), "
            f"from the model above ({'aligned' if is_aligned else 'not aligned'}, {'scaled to metres' if is_scaled else 'not scaled'}, {'pruned' if is_pruned else 'not pruned'})."
        ),
        undistort_btn,
    ])
    return (undistort_btn,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Undistorts the final model (scaled and pruned if available) into PINHOLE images + `sparse/0`: the input for notebook 02 and gsplat.
    """)


@app.cell
def _(
    final_path,
    frames_root,
    is_aligned,
    is_pruned,
    is_scaled,
    scene_dir,
    undistort_btn,
    workspace,
):
    _tag = short_hash([str(final_path), (final_path / "images.bin").stat().st_mtime])
    undistorted_dir = scene_dir / "undistorted" / f"{workspace.name}__{_tag}"
    _sparse0 = undistorted_dir / "sparse" / "0"

    if undistort_btn.value and not (_sparse0 / "images.bin").exists():
        shutil.rmtree(undistorted_dir, ignore_errors=True)
        undistorted_dir.mkdir(parents=True)  # COLMAP only creates the last folder of output_path
        _secs = run_logged(
            lambda: pycolmap.undistort_images(
                output_path=undistorted_dir, input_path=final_path,
                image_path=frames_root, output_type="COLMAP",
            ),
            workspace / "logs" / f"undistort_{undistorted_dir.name}.log", "Undistorting",
        )
        _sparse0.mkdir(parents=True, exist_ok=True)
        for _f in list((undistorted_dir / "sparse").glob("*.bin")):
            _f.rename(_sparse0 / _f.name)
        log_step(scene_dir, "undistort", dict(model=str(final_path), aligned=is_aligned, scaled=is_scaled, pruned=is_pruned),
                 dict(undistorted_dir=str(undistorted_dir), seconds=round(_secs, 1)))

    mo.stop(
        not (_sparse0 / "images.bin").exists(),
        mo.callout(mo.md("Not undistorted yet → press **Undistort for gsplat**."), kind="info"),
    )
    _cam = next(iter(pycolmap.Reconstruction(_sparse0).cameras.values()))
    mo.callout(mo.md(
        f"Ready for training: `{undistorted_dir}`  \n"
        f"{len(list((undistorted_dir / 'images').rglob('*.jpg')))} images, camera `{_cam.model.name}` "
        f"{_cam.width}×{_cam.height}, params {[round(float(v), 1) for v in _cam.params]}.  \n"
        "Next: `02_depth_prior.py` (dense starting points), then training."
    ), kind="success")
    return (undistorted_dir,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Writes the mirror masks for the undistorted frames to `<undistorted>/masks/mirrors_<hash>/` (hash of the planes), automatically once undistorted and whenever the saved planes change: one PNG per frame that sees a mirror (COLMAP's format, black = ignore), plus `mirrors.json` with the planes (normal = reflecting side), the masked share per frame, and up to 64 centres of the cameras that see each mirror (notebook 03's keep-out). Shows a few masked frames.
    """)


@app.cell
def _(mirror_planes, scene_dir, undistorted_dir):
    mo.stop(not mirror_planes, mo.md("_No mirror planes (step 8b), so no mirror masks._"))
    mirror_mask_dir = undistorted_dir / "masks" / f"mirrors_{short_hash(mirror_planes)}"
    _meta = mirror_mask_dir / "mirrors.json"
    if not _meta.exists():
        _t0 = time.time()
        _rec = pycolmap.Reconstruction(undistorted_dir / "sparse" / "0")
        _masked, _viewers = {}, {_p["name"]: [] for _p in mirror_planes}
        _ids = sorted(_rec.reg_image_ids(), key=lambda _i: _rec.image(_i).name)
        for _i in mo.status.progress_bar(_ids, title="Writing mirror masks"):
            _im = _rec.image(_i)
            _m, _seen = mirror_mask(mirror_planes, _rec, _im)
            if _m is None:
                continue
            _out = mirror_mask_dir / f"{_im.name}.png"
            _out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(_out), _m)
            _masked[_im.name] = round(float((_m == 0).mean()), 4)
            for _n in _seen:
                _viewers[_n].append(_im.projection_center().tolist())
        _planes = []
        for _p in mirror_planes:
            _o, _u, _v, _n, _h = mirror_frame(_p)
            _c = _viewers[_p["name"]]
            _planes.append(_p | dict(normal=_n.tolist(), axes=[_u.tolist(), _v.tolist()], frames=len(_c),
                                     viewers=[_c[_k] for _k in np.linspace(0, len(_c) - 1, min(64, len(_c))).astype(int)] if _c else []))
        mirror_mask_dir.mkdir(parents=True, exist_ok=True)
        _meta.write_text(json.dumps(dict(planes=_planes, masked=_masked), indent=2))  # last: marks the folder complete
        log_step(scene_dir, "mirror_masks", dict(dataset=str(undistorted_dir), planes=len(_planes)),
                 dict(mask_dir=str(mirror_mask_dir), frames=len(_masked), seconds=round(time.time() - _t0, 1)))

    _info = json.loads(_meta.read_text())
    _names = sorted(_info["masked"])
    _tiles = []
    for _name in [_names[_k] for _k in np.linspace(0, len(_names) - 1, min(6, len(_names))).astype(int)] if _names else []:
        _rgb = read_small(undistorted_dir / "images" / _name, 360)
        _mk = cv2.resize(cv2.imread(str(mirror_mask_dir / f"{_name}.png"), cv2.IMREAD_GRAYSCALE),
                         (_rgb.shape[1], _rgb.shape[0]), interpolation=cv2.INTER_NEAREST) == 0
        _rgb[_mk] = (0.45 * _rgb[_mk] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
        _tiles.append(mo.vstack([mo.image(jpeg_bytes(_rgb)), mo.md(f"<small>{_name}</small>")]))
    mo.vstack([
        mo.callout(mo.md(
            f"Mirror masks: **{len(_names)} frames** see a mirror → `{mirror_mask_dir}`.  \n"
            + "  \n".join(f"{_p['name']}: seen in {_p['frames']} frames" for _p in _info["planes"])
            + "  \nNotebook 02 offers them for stereo fusion and prompted depth, notebook 03 for training. A wall "
            "between a camera and a mirror is caught by an occlusion check on the frame's own 3D points; a person in "
            "front of the mirror is masked too."
        ), kind="success" if _names else "warn"),
        mo.hstack(_tiles, justify="start", wrap=True, gap=0.5),
    ])


if __name__ == "__main__":
    app.run()
