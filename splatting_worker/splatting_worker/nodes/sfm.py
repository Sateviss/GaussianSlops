"""Sparse reconstruction with the COLMAP binary: Features, Match, Global / Incremental Mapper (BLENDER_PLAN.md §7).

Image names in the database are `<capture id>/<frame name>`. COLMAP reads every image from one root folder, so
Features builds that root inside its bake: `images/<capture id>` is a directory junction (Windows) or symlink to
the capture's own frame folder, so no frame is copied. Ported from notebooks/01_video_to_sparse.py (steps 3–6:
feature cell, matching cell, mapping cell, `match_matrix`, `model_stats`, `equiv_35mm`).
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from ..images import read_image
from ..runtime import Job, JobError, node

PAIR_ID_BASE = 2147483647  # COLMAP's pair_id = id1 * base + id2 (id1 < id2)
_COUNTER = re.compile(r"\[(\d+)/(\d+)")


# ---- helpers -------------------------------------------------------------------------------------

def link_dir(src: Path, dst: Path) -> None:
    """dst → src without copying: a directory junction on Windows (no admin rights needed), else a symlink."""
    src, dst = Path(src).resolve(), Path(dst)
    if not src.is_dir():
        raise JobError(f"frame folder not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dst):
        if os.path.realpath(dst) == os.path.realpath(src):
            return
        if dst.is_junction() or dst.is_symlink():
            os.rmdir(dst) if dst.is_junction() else os.unlink(dst)
        else:
            raise JobError(f"{dst} exists and is not a link")
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(src), str(dst))
    else:
        os.symlink(src, dst, target_is_directory=True)


def link_or_copy(src: Path, dst: Path, names: list[str], on_file=None) -> str:
    """Make `dst/<name>` show `src/<name>`: a directory link where the file system has them, else a copy of just
    these files (exFAT and FAT drives have no links of any kind). Copies already made are kept. Returns
    "linked" or "copied"."""
    if not Path(src).is_dir():
        raise JobError(f"frame folder not found: {src}")
    try:
        link_dir(src, dst)
        return "linked"
    except (OSError, JobError):
        pass  # no links here (WinError 1 on exFAT), or a copy from an interrupted bake
    from concurrent.futures import ThreadPoolExecutor

    dst.mkdir(parents=True, exist_ok=True)

    def one(name):
        a, b = Path(src) / name, dst / name
        if not (b.is_file() and b.stat().st_size == a.stat().st_size):
            shutil.copyfile(a, b)
        if on_file:
            on_file()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, names))
    return "copied"


def db_query(db: Path, sql: str, args=()) -> list:
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)) as con:
        return con.execute(sql, args).fetchall()


def equiv_35mm(f_px: float, width: int, height: int) -> float:
    """35 mm-equivalent focal length (diagonal convention, as phones and EXIF state it)."""
    return f_px * float(np.hypot(36, 24)) / float(np.hypot(width, height))


def counter(job: Job, offset: int = 0, total: int | None = None):
    """on_line callback for COLMAP's "[i/n]" progress lines: fraction of `total` (or n) after `offset`."""

    def on_line(line: str):
        m = _COUNTER.search(line)
        if m:
            i, n = int(m.group(1)), int(m.group(2))
            t = total or n
            if t:
                job.progress.set(fraction=(offset + i) / t)

    return on_line


def colmap(job: Job, command: str, options: dict, on_line=None) -> None:
    args = [job.tool("colmap"), command]
    for k, v in options.items():
        if v is None:
            continue
        args += [f"--{k}", int(v) if isinstance(v, bool) else v]
    job.run_tool(args, on_line=on_line)


def gpu_options(job: Job, prefix: str) -> dict:
    out = {f"{prefix}.gpu_index": int(job.perf.get("gpu_index", 0) or 0)}
    threads = int(job.perf.get("threads", 0) or 0)
    if threads > 0:
        out[f"{prefix}.num_threads"] = threads
    return out


def image_root(h: dict) -> Path:
    return Path(h.get("bake_dir") or "") / h["image_root"]  # absolute roots stay absolute


def capture_of(name: str) -> str:
    return name.rsplit("/", 1)[0]


def camera_params(model: str, focal_factor: float, width: int, height: int) -> str:
    """Start parameters for COLMAP's reader: focal = factor × long side, principal point = frame centre, no
    distortion. Uses pycolmap's own parameter layout per camera model."""
    import pycolmap

    cam = pycolmap.Camera.create_from_model_name(1, model, focal_factor * max(width, height), width, height)
    return ",".join(f"{float(v):.6g}" for v in cam.params)


# ---- Features ------------------------------------------------------------------------------------

@node("features")
def features(job: Job) -> dict:
    """SIFT features of every frame into a fresh database. One feature_extractor call per capture with
    `single_camera`, so every capture becomes exactly one COLMAP camera, with its own start intrinsics."""
    s = job.settings
    h = job.input("frames")
    root = Path(h.get("bake_dir") or "")
    caps = h.get("captures", [])
    images = job.out_dir / "images"
    db = job.out_dir / "database.db"
    if db.exists():
        db.unlink()  # an interrupted bake: start the database over (COLMAP would skip finished images, but
        # a half-written camera list per capture is not worth reasoning about)
    total = sum(len(c.get("names", [])) for c in caps)
    job.progress.set(message="extracting features")
    dsp = bool(s.get("dsp_sift", True))
    done, out_caps, info = 0, [], {}
    for c in caps:
        names = list(c.get("names", []))
        if not names:
            continue
        how = link_or_copy(root / c["dir"], images / c["id"], names)
        if how == "copied":
            info["_copied"] = "frames copied into this bake: the drive has no folder links (exFAT/FAT)"
            print(f"{c['id']}: no folder links on this drive, copied {len(names)} frames", flush=True)
        lst = job.out_dir / "lists" / f"{c['id'].replace('/', '__')}.txt"
        lst.parent.mkdir(parents=True, exist_ok=True)
        lst.write_text("\n".join(f"{c['id']}/{n}" for n in names) + "\n", encoding="utf-8")
        intr = c.get("intrinsics") or {}
        opts = {
            "database_path": db, "image_path": images, "image_list_path": lst,
            "ImageReader.single_camera": True,
            "ImageReader.camera_model": intr.get("model") or "SIMPLE_RADIAL",
            "FeatureExtraction.max_image_size": int(s.get("max_image_size", 3200)),
            "FeatureExtraction.use_gpu": not dsp,  # DSP-SIFT and affine shape exist only in the CPU extractor
            "SiftExtraction.max_num_features": int(s.get("max_features", 8192)),
            "SiftExtraction.estimate_affine_shape": dsp,
            "SiftExtraction.domain_size_pooling": dsp,
            **gpu_options(job, "FeatureExtraction"),
        }
        f = float(intr.get("focal_factor") or 0.0)
        if f > 0:
            img = read_image(root / c["dir"] / names[0])  # pixels as stored, as COLMAP reads them
            if img is None:
                raise JobError(f"can't read {root / c['dir'] / names[0]}")
            opts["ImageReader.camera_params"] = camera_params(opts["ImageReader.camera_model"], f, img.shape[1],
                                                              img.shape[0])
        job.progress.set(message=f"features · {c['id']}")
        colmap(job, "feature_extractor", opts, on_line=counter(job, done, total))
        done += len(names)
        out_caps.append({k: v for k, v in c.items() if k not in ("dir",)})

    # Per capture: its camera, start focal, keypoints.
    rows = db_query(db, "SELECT i.name, i.camera_id, k.rows FROM images i LEFT JOIN keypoints k USING(image_id)")
    cams = {cid: (model, w, h_, np.frombuffer(p, np.float64))
            for cid, model, w, h_, p in db_query(db, "SELECT camera_id, model, width, height, params FROM cameras")}
    model_names = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV"}
    for c in out_caps:
        mine = [(cid, kp or 0) for n, cid, kp in rows if capture_of(n) == c["id"]]
        cids = sorted({cid for cid, _ in mine})
        c["camera_ids"] = cids
        kp = np.array([k for _, k in mine]) if mine else np.zeros(1)
        if not cids:
            info[c["id"]] = "no images read"
            continue
        model, w, h_, p = cams[cids[0]]
        fx = float(p[0])
        info[c["id"]] = (f"{len(mine)} frames · {model_names.get(model, model)} {w}×{h_} · start f {fx / max(w, h_):.3f} × "
                         f"long side ({equiv_35mm(fx, w, h_):.0f} mm eq.) · median {int(np.median(kp))} keypoints")
        if len(cids) > 1:
            info[f"_cams_{c['id']}"] = f"⚠ {c['id']}: {len(cids)} cameras (frames of different sizes)"
        print(f"{c['id']}: {info[c['id']]}", flush=True)
    empty = sum(1 for _n, _c, kp in rows if not kp)
    if empty:
        info["_empty"] = f"⚠ {empty} frames without keypoints"
    out = {"type": "database", "file": "database.db", "image_root": "images", "captures": out_caps,
           "n_images": len(rows)}
    return dict(outputs={"database": out}, info=info)


# ---- Match ---------------------------------------------------------------------------------------

def match_matrix(db: Path) -> tuple[np.ndarray, list[str]]:
    """Verified inlier counts between every pair of images, in name order (notebook 01 `match_matrix`)."""
    names = dict(db_query(db, "SELECT image_id, name FROM images"))
    ids = sorted(names, key=names.get)
    order = {iid: k for k, iid in enumerate(ids)}
    M = np.zeros((len(ids), len(ids)), np.int32)
    for pair_id, rows in db_query(db, "SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0"):
        id2 = pair_id % PAIR_ID_BASE
        id1 = (pair_id - id2) // PAIR_ID_BASE
        if id1 in order and id2 in order:
            M[order[id1], order[id2]] = M[order[id2], order[id1]] = rows
    return M, [names[i] for i in ids]


def link_curve(M: np.ndarray, min_inliers: int = 15) -> np.ndarray:
    """Verified pairs linking images ≤ i with images > i. Where it drops to ~0 the model splits (chat §9)."""
    n = len(M)
    if n < 2:
        return np.zeros(0, np.int64)
    S = (M >= min_inliers).astype(np.int64).cumsum(0).cumsum(1)
    return np.array([S[i, n - 1] - S[i, i] for i in range(n - 1)])


def plot_matches(M: np.ndarray, names: list[str], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cut = link_curve(M)
    bounds = [i for i in range(1, len(names)) if capture_of(names[i]) != capture_of(names[i - 1])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), dpi=100, gridspec_kw=dict(width_ratios=[1, 1.6]))
    a.imshow(np.log1p(M), cmap="magma", interpolation="nearest")
    for x in bounds:
        a.axhline(x - 0.5, color="white", lw=0.5)
        a.axvline(x - 0.5, color="white", lw=0.5)
        b.axvline(x - 0.5, color="#999", lw=0.8, ls=":")
    a.set_title("verified inliers (log), image × image", fontsize=9)
    b.plot(cut, lw=0.8, color="#4c78a8")
    weak = np.flatnonzero(cut < 5)
    b.scatter(weak, cut[weak], s=8, color="red", label=f"weak links ({len(weak)})", zorder=3)
    b.set_title("pairs linking images ≤ i with images > i; dotted = capture boundaries", fontsize=9)
    b.set_xlabel("image i (by capture, then name)")
    b.grid(alpha=0.3)
    if len(weak):
        b.legend(fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


@node("match")
def match(job: Job) -> dict:
    """Copy Features' database and match it with one of COLMAP's matchers (sequential + loop detection by
    default). Descriptors are dropped from the copy afterwards: the mappers only need keypoints and matches."""
    s = job.settings
    h = job.input("database")
    src = Path(h["bake_dir"]) / h["file"]
    db = job.out_dir / "database.db"
    job.progress.set(message="copying the database")
    shutil.copyfile(src, db)
    common = {"database_path": db, "FeatureMatching.guided_matching": bool(s.get("guided", True)),
              **gpu_options(job, "FeatureMatching")}
    mode = s.get("mode", "SEQUENTIAL")
    vocab = s.get("vocab_tree", "")
    job.progress.set(message="matching", fraction=0.0)
    if mode == "SEQUENTIAL":
        colmap(job, "sequential_matcher", {
            **common, "SequentialMatching.overlap": int(s.get("overlap", 20)),
            "SequentialMatching.quadratic_overlap": bool(s.get("quadratic", True)),
            "SequentialMatching.loop_detection": bool(s.get("loop_detection", True)),
            "SequentialMatching.vocab_tree_path": vocab if s.get("loop_detection", True) else None,
        }, on_line=counter(job))
    elif mode == "EXHAUSTIVE":
        colmap(job, "exhaustive_matcher", common, on_line=counter(job))
    elif mode == "VOCAB_TREE":
        colmap(job, "vocab_tree_matcher", {
            **common, "VocabTreeMatching.vocab_tree_path": vocab,
            "VocabTreeMatching.num_images": int(s.get("vocab_images", 100)),
        }, on_line=counter(job))
    else:
        raise JobError(f"unknown matching mode {mode}")

    job.progress.set(message="dropping descriptors")
    with closing(sqlite3.connect(db)) as con:
        con.execute("DELETE FROM descriptors")
        con.commit()
        con.execute("VACUUM")

    M, names = match_matrix(db)
    plot_matches(M, names, job.out_dir / "plots" / "matches.png")
    pairs = int((np.triu(M, 1) > 0).sum())
    lonely = [n for n, row in zip(names, M) if not row.any()]
    cut = link_curve(M)
    info = {"verified pairs": f"{pairs} ({pairs / max(len(names), 1):.1f} per image)"}
    by_cap: dict[str, list[int]] = {}
    for n, row in zip(names, M):
        by_cap.setdefault(capture_of(n), []).append(int((row > 0).sum()))
    for cid, deg in by_cap.items():
        info[cid] = f"{len(deg)} frames, median {int(np.median(deg))} matched images"
    if lonely:
        info["_lonely"] = f"⚠ {len(lonely)} frames match no other frame"
    weak = int((cut < 5).sum())
    if weak:
        info["_weak"] = f"⚠ {weak} places where < 5 pairs link earlier and later frames: the model may split there"
    out = dict(h, file="database.db", image_root=str(image_root(h)), plot="plots/matches.png", matched=True)
    out.pop("bake_dir", None), out.pop("hash", None), out.pop("ready", None)
    return dict(outputs={"database": out}, info=info, images=["plots/matches.png"])


# ---- Mappers -------------------------------------------------------------------------------------

# Per-point attributes the mappers store in points.npz (key: dtype), read by the add-on's Point Attributes.
POINT_ATTRIBUTES = {"error": "float", "views": "int", "angle": "float"}

def model_stats(rec) -> dict:
    """Summary of a reconstruction plus one row per camera (notebook 01 `model_stats`)."""
    per_cam, folder = {}, {}
    for iid in rec.reg_image_ids():
        im = rec.image(iid)
        per_cam[im.camera_id] = per_cam.get(im.camera_id, 0) + 1
        folder.setdefault(im.camera_id, capture_of(im.name))
    cams = []
    for cid, cam in rec.cameras.items():
        K = cam.calibration_matrix()
        cams.append(dict(camera_id=cid, capture=folder.get(cid, "?"), model=cam.model.name,
                         images=per_cam.get(cid, 0), width=cam.width, height=cam.height,
                         fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                         params=[float(v) for v in cam.params]))
    return dict(registered=rec.num_reg_images(), points=rec.num_points3D(),
                reproj_px=float(rec.compute_mean_reprojection_error()),
                track_len=float(rec.compute_mean_track_length()), cameras=cams)


def _cam_from_world(im):
    c = im.cam_from_world
    return c() if callable(c) else c


def triangulation_angles(rays: np.ndarray, track_len: np.ndarray) -> np.ndarray:
    """Largest angle (°) between any two unit rays of each track (rays concatenated, `track_len` per point)."""
    out = np.zeros(len(track_len))
    off = np.concatenate([[0], np.cumsum(track_len)])
    for k, (a, b) in enumerate(zip(off[:-1], off[1:])):
        if b - a > 1:
            r = rays[a:b]
            out[k] = np.degrees(np.arccos(np.clip((r @ r.T).min(), -1.0, 1.0)))
    return out


def point_table(rec, image_ids: list[int], pids: list[int] | None = None) -> dict:
    """Per point of `rec` (all, or `pids` in that order): xyz, rgb, ids and the point attributes error (px),
    views (track length) and angle (largest triangulation angle, °), plus the tracks as `track` (index into
    `image_ids` per observation, points in order, `views` long each)."""
    index = {iid: k for k, iid in enumerate(image_ids)}
    pids = list(rec.points3D.keys()) if pids is None else [int(p) for p in pids]
    n = len(pids)
    xyz = np.empty((n, 3), np.float32)
    rgb = np.empty((n, 3), np.uint8)
    err = np.empty(n, np.float32)
    views = np.empty(n, np.int32)
    track = []
    for k, pid in enumerate(pids):
        p = rec.points3D[pid]
        xyz[k], rgb[k], err[k] = p.xyz, p.color, p.error
        t = [index[e.image_id] for e in p.track.elements]
        views[k] = len(t)
        track.extend(t)
    track = np.asarray(track, np.int32)
    centres = np.array([np.asarray(rec.image(i).projection_center()) for i in image_ids], np.float64).reshape(-1, 3)
    rays = centres[track] - np.repeat(xyz.astype(np.float64), views, axis=0)
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    angle = triangulation_angles(rays, views).astype(np.float32)
    return dict(xyz=xyz, rgb=rgb, ids=np.asarray(pids, np.int64), error=err, views=views, angle=angle, track=track)


def export_model(rec, out_dir: Path) -> dict:
    """cameras.npz and points.npz for the add-on (Blender has no pycolmap): the points carry their attributes
    (error, views, angle) and tracks, read by Point Attributes and the Viewer."""
    ids = sorted(rec.reg_image_ids(), key=lambda i: rec.image(i).name)
    names, R, C, K = [], [], [], []
    for iid in ids:
        im = rec.image(iid)
        cfw = _cam_from_world(im)
        cam = rec.cameras[im.camera_id]
        Km = cam.calibration_matrix()
        names.append(im.name)
        R.append(np.asarray(cfw.rotation.matrix()).T)  # world from camera
        C.append(np.asarray(im.projection_center()))
        K.append([Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2], cam.width, cam.height])
    np.savez(out_dir / "cameras.npz", names=np.array(names), image_ids=np.array(ids, np.int64),
             R=np.array(R, np.float64).reshape(-1, 3, 3), C=np.array(C, np.float64).reshape(-1, 3),
             K=np.array(K, np.float64).reshape(-1, 6))
    table = point_table(rec, ids)
    np.savez(out_dir / "points.npz", **table)
    return dict(n_cameras=len(ids), n_points=len(table["ids"]))


def finish_mapping(job: Job, sparse: Path, db_handle: dict) -> dict:
    """Pick the largest model, export it for the Viewer, report its health (notebook 01 step 6)."""
    import pycolmap

    models = {}
    for d in sorted(sparse.iterdir()) if sparse.is_dir() else []:
        if d.is_dir() and (d / "images.bin").is_file():
            models[d.name] = pycolmap.Reconstruction(str(d))
    if not models:
        raise JobError("COLMAP made no model: too few matches (see log). Try Exhaustive matching")
    main = max(models, key=lambda k: models[k].num_reg_images())
    rec = models[main]
    job.progress.set(message="exporting the model")
    export_model(rec, job.out_dir)
    st = model_stats(rec)
    total = int(db_handle.get("n_images") or sum(len(c.get("names", [])) for c in db_handle.get("captures", [])))
    frac = st["registered"] / max(total, 1)
    info = {"registered": f"{st['registered']} of {total} frames ({frac:.0%})" + ("" if frac > 0.9 else "  ⚠"),
            "points": f"{st['points']:,}",
            "reprojection error": f"{st['reproj_px']:.2f} px" + ("" if st["reproj_px"] < 1 else "  ⚠ (healthy < 1)"),
            "track length": f"{st['track_len']:.1f}" + ("" if st["track_len"] >= 3 else "  ⚠ (healthy > 3)")}
    starts = {c["id"]: (c.get("intrinsics") or {}).get("focal_factor") for c in db_handle.get("captures", [])}
    for cam in st["cameras"]:
        long_side = max(cam["width"], cam["height"])
        line = (f"{cam['images']} frames · f {cam['fx'] / long_side:.3f} × long side "
                f"({equiv_35mm(cam['fx'], cam['width'], cam['height']):.0f} mm eq.)")
        f0 = starts.get(cam["capture"])
        if f0:
            ratio = cam["fx"] / long_side / f0
            line += f", {ratio:.2f}× the start" + ("" if 0.9 <= ratio <= 1.2 else "  ⚠ (lock intrinsics?)")
        if abs(cam["cx"] - cam["width"] / 2) > 0.05 * cam["width"] or abs(cam["cy"] - cam["height"] / 2) > 0.05 * cam["height"]:
            line += "  ⚠ principal point off centre"
        info[cam["capture"]] = line
    others = [f"#{k}: {m.num_reg_images()} frames" for k, m in models.items() if k != main]
    if others:
        info["_split"] = (f"⚠ split into {len(models)} models, kept the largest (#{main}); others: {', '.join(others)}. "
                          "Try Exhaustive matching or the other mapper")
    coords = {"root": job.hash, "matrix": np.eye(4).tolist(), "aligned": False}
    common = dict(model=f"sparse/{main}", image_root=db_handle.get("image_root"), coords=coords)
    outputs = {
        "cameras": dict(type="cameras", file="cameras.npz", captures=db_handle.get("captures", []),
                        n=st["registered"], **common),
        "points": dict(type="points", file="points.npz", n=st["points"], visibility="tracks",
                       attributes=POINT_ATTRIBUTES, **common),
    }
    return dict(outputs=outputs, info=info)


def _db_and_images(job: Job) -> tuple[dict, Path, Path]:
    """The matched database copied into this bake (COLMAP's mappers write to the database they read, and an
    upstream bake must never change), and the image root."""
    h = job.input("database")
    if not h.get("matched"):
        raise JobError("the database has no matches: put a Match node between Features and the mapper")
    db = job.out_dir / "database.db"
    job.progress.set(message="copying the database")
    shutil.copyfile(Path(h["bake_dir"]) / h["file"], db)
    return h, db, image_root(h)


@node("global_mapper")
def global_mapper(job: Job) -> dict:
    s = job.settings
    h, db, images = _db_and_images(job)
    sparse = job.out_dir / "sparse"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)
    job.progress.set(message="global mapping", fraction=0.05)

    stages = ["rotation averaging", "track establishment", "global positioning", "bundle adjustment",
              "retriangulation"]

    def on_line(line: str):
        low = line.lower()
        for k, st in enumerate(stages):
            if st in low:
                job.progress.set(fraction=0.1 + 0.85 * k / len(stages), message=st)

    colmap(job, "global_mapper", {
        "database_path": db, "image_path": images, "output_path": sparse,
        "GlobalMapper.ba_refine_focal_length": bool(s.get("refine_focal", True)),
        "GlobalMapper.ba_refine_extra_params": bool(s.get("refine_distortion", True)),
        "GlobalMapper.keep_max_num_tracks": int(s.get("max_tracks", 0)) or None,
        "GlobalMapper.gp_gpu_index": int(job.perf.get("gpu_index", 0) or 0),
        "GlobalMapper.num_threads": int(job.perf.get("threads", 0) or 0) or None,
    }, on_line=on_line)
    db.unlink()
    return finish_mapping(job, sparse, h)


@node("incremental_mapper")
def incremental_mapper(job: Job) -> dict:
    s = job.settings
    h, db, images = _db_and_images(job)
    sparse = job.out_dir / "sparse"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)
    total = int(h.get("n_images") or 1)
    reg = re.compile(r"Registering image #\d+ \((\d+)\)")

    def on_line(line: str):
        m = reg.search(line)
        if m:
            job.progress.set(fraction=min(0.95, int(m.group(1)) / total), message=f"registered {m.group(1)} of {total}")

    refine = bool(s.get("refine_focal", True))
    distortion = bool(s.get("refine_distortion", True))
    relaxed = bool(s.get("relaxed", False))
    colmap(job, "mapper", {
        "database_path": db, "image_path": images, "output_path": sparse,
        "Mapper.ba_refine_focal_length": refine, "Mapper.ba_refine_extra_params": distortion,
        "Mapper.init_min_tri_angle": float(s.get("init_min_tri_angle", 16.0)),
        # Stop each global BA once converged: the default 0 runs every iteration (hours above 1000 images).
        "Mapper.ba_global_function_tolerance": 1e-6,
        "Mapper.abs_pose_min_num_inliers": 15 if relaxed else None,
        "Mapper.abs_pose_min_inlier_ratio": 0.15 if relaxed else None,
        "Mapper.min_num_matches": 10 if relaxed else None,
        "Mapper.num_threads": int(job.perf.get("threads", 0) or 0) or None,
    }, on_line=on_line)
    db.unlink()
    return finish_mapping(job, sparse, h)


# ---- Model editing -------------------------------------------------------------------------------

def points_keep(h: dict | None) -> np.ndarray | None:
    """Filter Points' kept-point mask over the points file (None: every point)."""
    k = (h or {}).get("keep")
    if not k:
        return None
    g = k["groups"][0]
    with np.load(Path(k.get("bake_dir") or "") / g["file"]) as z:
        return z[g.get("key", "values")].astype(bool)


def keep_selected_frames(rec, cams: dict) -> list[str]:
    """Cameras through Select Cameras: deregister the frames not kept (COLMAP's `deregister_frame`, as notebook 02
    builds its PatchMatch subset). Returns their names."""
    keep = points_keep(cams)  # same mask format as Filter Points'
    if keep is None:
        return []
    with np.load(Path(cams["bake_dir"]) / cams["file"]) as z:
        ids = z["image_ids"]
    gone = []
    for iid in ids[~keep]:
        if rec.exists_image(int(iid)) and rec.image(int(iid)).has_pose:
            gone.append(rec.image(int(iid)).name)
            rec.deregister_frame(rec.image(int(iid)).frame_id)
    return gone


@node("register_images")
def register_images(job: Job) -> dict:
    """Drop the frames the add-on lists (`plan.drop`) (COLMAP's `deregister_frame`: their observations go, points
    left with < 2 drop out). Unless `remove_only`, register them again and every frame of the database no model has
    yet, one by one with COLMAP's mapper steps: PnP, triangulation, local bundle adjustment, the kept frames' poses
    fixed. No global retriangulation or bundle adjustment (19 GB on 7000 frames). Points a Filter
    Points removed are deleted first, so registration only trusts the kept ones. Ref: notebook 01 §6c."""
    import time

    import pycolmap

    t0 = time.time()
    h_db, cams, pts = job.input("database", required=False), job.input("cameras"), job.input("points", required=False)
    root = Path(cams["bake_dir"])
    rec = pycolmap.Reconstruction(str(root / cams["model"]))
    unselected = set(keep_selected_frames(rec, cams))  # left out, never registered again
    before = {rec.image(i).name for i in rec.reg_image_ids()}
    keep = points_keep(pts)
    removed_points = 0
    if keep is not None:
        with np.load(Path(pts["bake_dir"]) / pts["file"]) as z:
            ids = z["ids"]
        for pid in ids[~keep]:
            if rec.exists_point3D(int(pid)):
                rec.delete_point3D(int(pid))
                removed_points += 1
    drop = set(job.plan.get("drop", []))
    lost_ids = [i for i in rec.reg_image_ids() if rec.image(i).name in drop]
    for i in lost_ids:
        rec.deregister_frame(rec.image(i).frame_id)
    if not job.settings.get("remove_only"):  # else: the dropped frames stay out, nothing is registered
        job.progress.set(message="reading the database", fraction=0.05)

        opts = pycolmap.IncrementalPipelineOptions()
        opts.fix_existing_frames = True  # kept frames keep their poses: only the dropped / new ones are placed
        opts.ba_refine_focal_length = False
        opts.ba_refine_extra_params = False
        opts.ba_refine_principal_point = False
        m_opts = opts.get_mapper()
        m_opts.abs_pose_refine_focal_length = False
        m_opts.abs_pose_refine_extra_params = False
        if job.settings.get("relaxed"):
            m_opts.abs_pose_min_num_inliers, m_opts.abs_pose_min_inlier_ratio = 15, 0.15
        db = pycolmap.Database.open(str(Path(h_db["bake_dir"]) / h_db["file"]))
        cache = pycolmap.DatabaseCache.create(db, pycolmap.DatabaseCacheOptions(min_num_matches=opts.min_num_matches))
        db.close()
        tri, ba = opts.get_triangulation(), opts.get_local_bundle_adjustment()
        mapper = pycolmap.IncrementalMapper(cache)
        mapper.begin_reconstruction(rec)
        reg0 = set(rec.reg_image_ids())
        todo = lost_ids + [i for i in cache.images if i not in reg0 and i not in lost_ids
                           and rec.image(i).name not in unselected]
        total, done, rounds = len(todo), 0, 0
        while todo:  # repeat: a registered frame adds points that can let its neighbours register
            rounds += 1
            got = []
            for i in todo:
                if mapper.register_next_image(m_opts, i):
                    mapper.triangulate_image(tri, i)
                    mapper.iterative_local_refinement(opts.ba_local_max_refinements, opts.ba_local_max_refinement_change,
                                                      m_opts, ba, tri, i)
                    got.append(i)
                    done += 1
                    job.progress.set(fraction=0.1 + 0.8 * done / max(total, 1),
                                     message=f"round {rounds}: registered {done} of {total}")
            if not got:
                break
            todo = [i for i in todo if i not in set(got)]
        mapper.end_reconstruction(False)  # the model is updated in place
        del mapper, cache
    job.progress.set(message="colours and export", fraction=0.92)
    image_root = cams.get("image_root")
    if image_root and Path(image_root).is_dir():
        rec.extract_colors_for_all_images(str(image_root))
    sparse = job.out_dir / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    rec.write(str(sparse))
    export_model(rec, job.out_dir)
    after = {rec.image(i).name for i in rec.reg_image_ids()}
    back, new = len(drop & after), len(after - before)
    info = {"frames": f"{len(before)} → {len(after)} registered",
            "dropped": f"{len(lost_ids)}, {back} came back" + (f"; {new} frames no model had" if new else ""),
            "points": f"{rec.num_points3D():,}" + (f" ({removed_points:,} filtered out first)" if removed_points else ""),
            "time": f"{time.time() - t0:.0f} s"}
    if job.settings.get("remove_only"):
        info["dropped"] = f"{len(lost_ids)} removed"
    elif len(lost_ids) - back:
        info["_left"] = f"{len(lost_ids) - back} dropped frames could not be registered again (left out)"
    common = dict(model="sparse/0", image_root=image_root, coords=cams.get("coords"))
    outputs = {
        "cameras": dict(type="cameras", file="cameras.npz", captures=cams.get("captures", []), n=len(after), **common),
        "points": dict(type="points", file="points.npz", n=rec.num_points3D(), visibility="tracks",
                       attributes=POINT_ATTRIBUTES, **common),
    }
    return dict(outputs=outputs, info=info)


def _load_model(job: Job):
    """(reconstruction, Cameras handle, points deleted first): the Cameras' model, minus the points a Filter Points
    on the linked Points removed."""
    import pycolmap

    cams, pts = job.input("cameras"), job.input("points", required=False)
    rec = pycolmap.Reconstruction(str(Path(cams["bake_dir"]) / cams["model"]))
    keep_selected_frames(rec, cams)
    keep, removed = points_keep(pts), 0
    if keep is not None:
        with np.load(Path(pts["bake_dir"]) / pts["file"]) as z:
            ids = z["ids"]
        for pid in ids[~keep]:
            if rec.exists_point3D(int(pid)):
                rec.delete_point3D(int(pid))
                removed += 1
    return rec, cams, removed


def _export_edited(job: Job, rec, cams: dict, info: dict) -> dict:
    """Write the edited model into the bake (sparse/0, cameras.npz, points.npz) and its output handles. Poses are
    fixed or gauge-fixed, so the Cameras' coordinate frame (Align / Scale) carries over."""
    image_root = cams.get("image_root")
    if image_root and Path(image_root).is_dir():
        job.progress.set(message="colours and export", fraction=0.92)
        rec.extract_colors_for_all_images(str(image_root))
    sparse = job.out_dir / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    rec.write(str(sparse))
    export_model(rec, job.out_dir)
    common = dict(model="sparse/0", image_root=image_root, coords=cams.get("coords"))
    outputs = {
        "cameras": dict(type="cameras", file="cameras.npz", captures=cams.get("captures", []),
                        n=rec.num_reg_images(), **common),
        "points": dict(type="points", file="points.npz", n=rec.num_points3D(), visibility="tracks",
                       attributes=POINT_ATTRIBUTES, **common),
    }
    return dict(outputs=outputs, info=info)


def _health(rec) -> tuple[int, float, float]:
    rec.update_point_3d_errors()  # stored errors are stale after triangulation / bundle adjustment
    return rec.num_points3D(), rec.compute_mean_reprojection_error(), rec.compute_mean_track_length()


def _health_info(before, after, removed: int) -> dict:
    """Short node lines: points, reprojection error and track length, before → after."""
    return {"points": f"{before[0]:,} → {after[0]:,}" + (f" ({removed:,} filtered out first)" if removed else ""),
            "error": f"{before[1]:.3f} → {after[1]:.3f} px", "track": f"{before[2]:.2f} → {after[2]:.2f} views"}


@node("triangulate")
def triangulate(job: Job) -> dict:
    """Triangulate the matches again with every pose fixed: COLMAP's `point_triangulator` (pycolmap
    `triangulate_points`: triangulation, track merging and completion, bundle adjustment of the points only). Clear
    Points starts from no points (COLMAP's default), else the existing tracks are extended. Runs on a copy of the
    database (COLMAP writes to the database it reads)."""
    import time

    import pycolmap

    t0 = time.time()
    rec, cams, removed = _load_model(job)
    before = _health(rec)
    _h, db, images = _db_and_images(job)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_global_function_tolerance = 1e-6
    job.progress.set(message="triangulating (poses fixed)", fraction=0.1)
    tmp_out = job.out_dir / "triangulated"
    tmp_out.mkdir(parents=True, exist_ok=True)
    rec = pycolmap.triangulate_points(rec, str(db), str(images), str(tmp_out),
                                      clear_points=bool(job.settings.get("clear_points", True)), options=opts,
                                      refine_intrinsics=bool(job.settings.get("refine_intrinsics", False)))
    shutil.rmtree(tmp_out, ignore_errors=True)
    db.unlink()
    info = {**_health_info(before, _health(rec), removed), "time": f"{time.time() - t0:.0f} s"}
    return _export_edited(job, rec, cams, info)


@node("bundle_adjust")
def bundle_adjust(job: Job) -> dict:
    """COLMAP's bundle adjustment of the whole model (Ceres, CPU: this pycolmap has no CUDA solver). Poses, focal,
    principal point and distortion refined by switch; with poses refined the gauge is fixed by two frames, so the
    model doesn't drift and Align / Scale still fit. Ceres' direct sparse solver is kept up to 100 000 images: its
    default switches to an iterative one above 1000 images (sample scene, 1296 frames, 529 k points: 58 s direct vs
    250 s iterative, same result)."""
    import time

    import pycolmap

    t0 = time.time()
    s = job.settings
    rec, cams, removed = _load_model(job)
    before = _health(rec)
    c0 = {i: np.asarray(rec.image(i).projection_center()) for i in rec.reg_image_ids()}
    o = pycolmap.BundleAdjustmentOptions()
    o.refine_focal_length = bool(s.get("refine_focal", True))
    o.refine_principal_point = bool(s.get("refine_principal_point", False))
    o.refine_extra_params = bool(s.get("refine_distortion", True))
    o.refine_rig_from_world = bool(s.get("refine_poses", True))
    o.refine_sensor_from_rig = False  # one camera per frame: no rigs
    o.print_summary = True
    o.ceres.loss_function_type = getattr(pycolmap.LossFunctionType, s.get("loss", "TRIVIAL"))
    o.ceres.max_num_images_direct_sparse_cpu_solver = 100000
    o.ceres.solver_options.max_num_iterations = int(s.get("max_iterations", 100))
    o.ceres.solver_options.function_tolerance = 1e-6
    threads = int(job.perf.get("threads", 0) or 0)
    o.ceres.solver_options.num_threads = threads or -1
    cfg = pycolmap.BundleAdjustmentConfig()
    for i in rec.reg_image_ids():
        cfg.add_image(i)
    if o.refine_rig_from_world:
        cfg.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    job.progress.set(message=f"bundle adjustment of {rec.num_reg_images():,} frames, "
                             f"{rec.num_points3D():,} points (no progress until it ends)", fraction=0.1)
    summary = pycolmap.create_default_bundle_adjuster(o, cfg, rec).solve()
    moved = np.array([np.linalg.norm(np.asarray(rec.image(i).projection_center()) - c) for i, c in c0.items()])
    report = summary.brief_report() if hasattr(summary, "brief_report") else ""
    its = re.search(r"Iterations: (\d+)", report)
    info = {**_health_info(before, _health(rec), removed),
            "solver": str(summary.termination_type).split(".")[-1].lower() + (f" · {its.group(1)} iterations" if its else ""),
            "time": f"{time.time() - t0:.0f} s"}
    if o.refine_rig_from_world and len(moved):
        info["moved"] = f"median {np.median(moved):.3g} · max {moved.max():.3g} units"
    return _export_edited(job, rec, cams, info)


def detect_aruco(gray: np.ndarray, dictionary: str) -> list[tuple[int, np.ndarray]]:
    """ArUco markers in one grey image: [(marker id, 4×2 corners)], sub-pixel refined, in COLMAP's pixel
    convention (pixel centres at +0.5) and the marker's own corner order (clockwise from its top-left), so corner k
    is the same physical corner in every frame. Ref: notebook 01 `detect_aruco`."""
    import cv2

    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)
    corners, ids, _ = det.detectMarkers(gray)
    return [] if ids is None else [(int(i), c[0].astype(np.float64) + 0.5) for c, i in zip(corners, ids.ravel())]


def triangulate_corners(rec, detections: dict, max_error_px: float = 3.0) -> dict:
    """(marker id, corner) → (xyz, inlier views) for every corner seen in ≥ 3 registered frames, with COLMAP's
    RANSAC triangulation through each camera model (distortion handled). Ref: notebook 01 `triangulate_corners`."""
    import pycolmap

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
        # The residual is an angle: the pixel threshold divided by the mean focal length.
        opts.ransac.max_error = max_error_px / float(np.mean([c.calibration_matrix()[0, 0] for c in cams]))
        res = pycolmap.estimate_triangulation(np.array([xy for _, xy in lst]), [_cam_from_world(im) for im in ims],
                                              cams, opts)
        if res is not None:
            out[key] = (np.asarray(res["xyz"], float).ravel(), int(np.sum(res["inliers"])))
    return out


@node("detect_markers")
def detect_markers(job: Job) -> dict:
    """ArUco markers in every registered frame, each corner triangulated (model coordinates of the input
    Cameras' files): markers.npz with ids, corners (m × 4 × 3, the marker's own corner order), views per corner,
    and every detection (frame index, id, 4 × 2 pixels) for the Viewer's frame overlay."""
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import pycolmap


    cams = job.input("cameras")
    dictionary = job.settings.get("dictionary", "DICT_6X6_250")
    rec = pycolmap.Reconstruction(str(Path(cams["bake_dir"]) / cams["model"]))
    keep_selected_frames(rec, cams)
    with np.load(Path(cams["bake_dir"]) / cams["file"]) as z:
        sel = points_keep(cams)
        names, image_ids = [str(n) for n in z["names"]], [int(i) for i in z["image_ids"]]
        if sel is not None:
            names = [n for n, k in zip(names, sel) if k]
            image_ids = [i for i, k in zip(image_ids, sel) if k]
    root = Path(cams.get("image_root") or "")
    job.progress.set(total=len(names), message="detecting markers")

    def one(name):
        img = read_image(root / name, cv2.IMREAD_GRAYSCALE)
        return [] if img is None else detect_aruco(img, dictionary)

    threads = int(job.perf.get("threads", 0) or 0) or None
    detections, rows = {}, []
    with ThreadPoolExecutor(threads) as pool:  # OpenCV releases the GIL
        for k, dets in enumerate(pool.map(one, names)):
            if dets:
                detections[image_ids[k]] = dets
                rows += [(k, mid, c) for mid, c in dets]
            job.progress.advance(1)
    job.progress.set(message="triangulating corners", fraction=0.95)
    corners = triangulate_corners(rec, detections)
    ids = sorted({m for m, _ in corners if all((m, k) in corners for k in range(4))})
    xyz = np.array([[corners[(m, k)][0] for k in range(4)] for m in ids], np.float64).reshape(-1, 4, 3)
    views = np.array([[corners[(m, k)][1] for k in range(4)] for m in ids], np.int32).reshape(-1, 4)
    np.savez(job.out_dir / "markers.npz", ids=np.array(ids, np.int32), corners=xyz, views=views,
             det_frame=np.array([r[0] for r in rows], np.int32), det_id=np.array([r[1] for r in rows], np.int32),
             det_xy=np.array([r[2] for r in rows], np.float64).reshape(-1, 4, 2))
    seen = {}
    for _k, mid, _c in rows:
        seen[mid] = seen.get(mid, 0) + 1
    info = {"frames": f"markers in {len(detections)} of {len(names)} frames",
            "markers": ", ".join(f"#{m} ({int(views[i].min())} views)" for i, m in enumerate(ids)) or "none triangulated"}
    lost = sorted(set(seen) - set(ids))
    if lost:
        info["_partial"] = (f"seen but not triangulated (a corner in < 3 frames or too little angle): "
                            f"{', '.join(f'#{m}' for m in lost)}")
    if not ids:
        info["_none"] = f"⚠ no {dictionary} marker triangulated: check the dictionary"
    out = dict(type="markers", file="markers.npz", n=len(ids), ids=ids, dictionary=dictionary,
               coords=cams.get("coords"), cameras=cams.get("hash"))
    return dict(outputs={"markers": out}, info=info)
