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
_VIDEO_TAGS = {"make": ("com.android.manufacturer", "com.apple.quicktime.make", "make"),
               "model": ("com.android.model", "com.apple.quicktime.model", "model")}


def read_exif(path) -> dict:
    """make, model, focal_mm, focal_35mm and the stored pixel size (EXIF orientation ignored, as COLMAP does)."""
    from PIL import ExifTags, Image

    with Image.open(path) as im:
        size = im.size
        exif = im.getexif()
        tags = dict(exif) | dict(exif.get_ifd(ExifTags.IFD.Exif))
    out = dict(width=size[0], height=size[1])
    for key, tag in (("make", 271), ("model", 272)):
        if tags.get(tag):
            out[key] = str(tags[tag]).strip("\x00 ")
    if tags.get(37386):
        out["focal_mm"] = round(float(tags[37386]), 3)
    if tags.get(41989):
        out["focal_35mm"] = float(tags[41989])
    return out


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
    if fmm:
        out["focal_mm"] = max(set(fmm), key=fmm.count)
    if f35:
        out["focal_35mm"] = max(set(f35), key=f35.count)
        out["focal_factor"] = round(focal_factor(out["focal_35mm"], e0["width"], e0["height"]), 6)
        if len(set(f35)) > 1:
            out["note"] = f"focal varies {f35[0]:g}–{f35[-1]:g} mm eq. (zoom or several lenses)"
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
