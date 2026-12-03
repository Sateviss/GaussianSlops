"""Detect EXIF (BLENDER_PLAN.md §7 Input & frames): camera make, model and focal length of every photo, read with
Pillow. Photo captures are split by device + stored size, so each group becomes its own COLMAP camera. Video frames
are not opened (frames decoded from video carry no EXIF); they get the container's make/model if it has one.
Ref: notebooks/01 `read_exif`, `equiv_35mm`.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from ..runtime import Job, node

DIAG_35MM = math.hypot(36, 24)
EXIF_IFD = 0x8769
FOCAL_PLANE_UNIT_MM = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}  # FocalPlaneResolutionUnit → mm
_VIDEO_TAGS = {"make": ("com.android.manufacturer", "com.apple.quicktime.make", "make"),
               "model": ("com.android.model", "com.apple.quicktime.model", "model")}


def focal_px(tags: dict, width: int, height: int) -> float | None:
    """Focal length in pixels from EXIF: FocalLength (mm) × FocalPlaneXResolution when the file has them (exact;
    Transform Frames writes them), else the 35 mm equivalent (a whole number, diagonal convention)."""
    mm, res, unit = tags.get(37386), tags.get(41486), tags.get(41488, 2)
    if mm and res and unit in FOCAL_PLANE_UNIT_MM:
        return float(mm) / FOCAL_PLANE_UNIT_MM[unit] * float(res)
    if tags.get(41989):
        return float(tags[41989]) / DIAG_35MM * math.hypot(width, height)
    return None


def read_exif(path) -> dict:
    """make, model, focal_mm, focal_35mm, focal_factor and the stored pixel size (EXIF orientation ignored, as
    COLMAP does)."""
    from PIL import Image

    with Image.open(path) as im:
        size = im.size
        exif = im.getexif()
        tags = dict(exif) | dict(exif.get_ifd(EXIF_IFD))
    out = dict(width=size[0], height=size[1])
    for key, tag in (("make", 271), ("model", 272)):
        if tags.get(tag):
            out[key] = str(tags[tag]).strip("\x00 ")
    if tags.get(37386):
        out["focal_mm"] = round(float(tags[37386]), 3)
    if tags.get(41989):
        out["focal_35mm"] = float(tags[41989])
    f = focal_px(tags, *size)
    if f:
        out["focal_factor"] = f / max(size)
    return out


def transformed_exif(src, before: tuple, after: tuple, scale: float) -> bytes | None:
    """The source photo's EXIF for a cropped / rotated / scaled copy: pixels upright as stored (Orientation 1),
    the new size, and the focal kept exact (focal-plane resolution from FocalLength) plus the rounded 35 mm
    equivalent. No thumbnail (it would show the uncropped photo). None when the source has no EXIF."""
    from PIL import Image

    with Image.open(src) as im:
        ex = im.getexif()
    if not len(ex):
        return None
    sub = ex.get_ifd(EXIF_IFD)
    f = focal_px(dict(ex) | dict(sub), *before)
    ex[274] = 1
    if 256 in ex:
        ex[256], ex[257] = after
    sub[40962], sub[40963] = after
    for tag in (41486, 41487, 41488):
        sub.pop(tag, None)
    if f:
        fn = f * scale
        sub[41989] = max(1, round(fn * DIAG_35MM / math.hypot(*after)))
        if sub.get(37386):
            sub[41486] = sub[41487] = fn / (float(sub[37386]) / 10.0)  # pixels per cm
            sub[41488] = 3
    return ex.tobytes()


def focal_factor(focal_35mm: float, width: int, height: int) -> float:
    """Focal as a share of the long side from the 35 mm equivalent (diagonal convention)."""
    return focal_35mm / DIAG_35MM * math.hypot(width, height) / max(width, height)


def group_key(e: dict) -> tuple:
    return e.get("make", ""), e.get("model", ""), e["width"], e["height"]


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or "unknown"


def summary(entries: list[dict]) -> dict:
    """One EXIF record for a group: the most common focal (photos of one phone lens share it)."""
    e0 = entries[0]
    out = {k: e0[k] for k in ("make", "model", "width", "height") if k in e0}
    f35 = sorted(e["focal_35mm"] for e in entries if e.get("focal_35mm"))
    fmm = sorted(e["focal_mm"] for e in entries if e.get("focal_mm"))
    ff = sorted(round(e["focal_factor"], 6) for e in entries if e.get("focal_factor"))
    if fmm:
        out["focal_mm"] = max(set(fmm), key=fmm.count)
    if f35:
        out["focal_35mm"] = max(set(f35), key=f35.count)
    if ff:
        out["focal_factor"] = max(set(ff), key=ff.count)
        if ff[-1] > ff[0] * 1.01:
            out["note"] = f"focal varies {ff[0]:.3f}–{ff[-1]:.3f} × long side (zoom or several lenses)"
    return out


@node("detect_exif")
def detect_exif(job: Job) -> dict:
    h = job.input("frames")
    root = Path(h.get("bake_dir") or "")
    caps = h.get("captures", [])
    photos = [c for c in caps if c.get("kind") != "video"]
    job.progress.set(total=sum(len(c.get("names", [])) for c in photos) or 1, message="reading EXIF")
    out, info = [], {}
    for c in caps:
        src = root / c["dir"]
        if c.get("kind") == "video":
            meta = (c.get("probe") or {}).get("metadata") or {}
            exif = {k: next((meta[t] for t in tags if meta.get(t)), None) for k, tags in _VIDEO_TAGS.items()}
            exif = {k: v for k, v in exif.items() if v}
            out.append(dict(c, dir=str(src), exif=exif))
            info[c["id"]] = " ".join(exif.values()) + " (video: no focal in the file)" if exif else "video: no EXIF"
            continue
        groups: dict[tuple, list] = {}
        for name in c.get("names", []):
            e = read_exif(src / name)
            groups.setdefault(group_key(e), []).append((name, e))
            job.progress.advance()
        for key, items in groups.items():
            e = summary([e for _n, e in items])
            cid = c["id"] if len(groups) == 1 else f"{c['id']}_{slug(' '.join(key[:2]))}_{key[2]}x{key[3]}"
            out.append(dict(c, id=cid, dir=str(src), names=[n for n, _e in items], width=key[2], height=key[3],
                            exif=e))
            focal = (f"{e['focal_35mm']:g} mm eq. = {e['focal_factor']:.3f} × long side" if e.get("focal_factor")
                     else "no focal in EXIF")
            info[cid] = f"{len(items)} photos · {e.get('make', '?')} {e.get('model', '')} {key[2]}×{key[3]} · {focal}"
            if e.get("note"):
                info[f"_note_{cid}"] = f"⚠ {cid}: {e['note']}"
    handle = {k: v for k, v in h.items() if k not in ("bake_dir", "hash", "ready")}
    return dict(outputs={"frames": dict(handle, captures=out)}, info=info)
