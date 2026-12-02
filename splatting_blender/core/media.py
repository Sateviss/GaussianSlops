"""Media node logic: find captures in a file or folder, probe videos with ffprobe.

One Media node = one input (a video, a photo, or a folder). A folder gives one capture per video and one
capture for all its photos (Detect EXIF later splits photos by device + resolution). Capture ids are
`<folder>/<video stem>` or `<folder>/photos`; they become image sub-folders and COLMAP image-name prefixes.
Ref: notebooks/01 `probe_video`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".tif", ".tiff"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_probe_cache: dict[tuple, dict] = {}


class MediaError(Exception):
    pass


def _sig(p: Path) -> list:
    st = p.stat()
    return [p.name, st.st_size, st.st_mtime_ns]


def scan(path: str, recursive: bool = False) -> list[dict]:
    """Captures in `path` (file or folder), without probing. Each: id, kind, path(s), signature."""
    p = Path(path)
    if not p.exists():
        raise MediaError(f"not found: {path}")
    if p.is_file():
        ext = p.suffix.lower()
        if ext in VIDEO_EXTS:
            return [dict(id=f"{p.parent.name}/{p.stem}", kind="video", path=str(p), sig=_sig(p))]
        if ext in PHOTO_EXTS:
            return [dict(id=f"{p.parent.name}/photos", kind="photos", dir=str(p.parent), files=[p.name], sig=[_sig(p)])]
        raise MediaError(f"not a video or photo: {p.name}")

    files = sorted(p.rglob("*") if recursive else p.iterdir())
    videos = [f for f in files if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
    photos = [f for f in files if f.is_file() and f.suffix.lower() in PHOTO_EXTS]
    caps = [dict(id=f"{v.parent.name}/{v.stem}", kind="video", path=str(v), sig=_sig(v)) for v in videos]
    # Photos grouped per folder (recursive scans may span several).
    by_dir: dict[Path, list[Path]] = {}
    for f in photos:
        by_dir.setdefault(f.parent, []).append(f)
    for d, fs in by_dir.items():
        caps.append(dict(id=f"{d.name}/photos", kind="photos", dir=str(d), files=[f.name for f in fs],
                         sig=[_sig(f) for f in fs]))
    if not caps:
        raise MediaError(f"no videos or photos in {p}")
    ids = [c["id"] for c in caps]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise MediaError(f"two captures share the id {sorted(dup)[0]}: use separate Media nodes")
    return caps


def probe_video(ffprobe: str, path: str) -> dict:
    """ffprobe the first video stream plus container tags. Phones store portrait video as landscape + a
    rotation tag; decoders apply it, so the *displayed* size is what COLMAP sees. Cached per file state."""
    p = Path(path)
    key = (str(p), *_sig(p)[1:])
    if key in _probe_cache:
        return _probe_cache[key]
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,avg_frame_rate,nb_frames,codec_name,pix_fmt,color_transfer"
             ":stream_side_data=rotation:stream_tags:format=duration:format_tags",
             "-of", "json", str(p)],
            capture_output=True, text=True, check=True, timeout=60, creationflags=_NO_WINDOW,
        ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        raise MediaError(f"ffprobe failed on {p.name}: {e}") from e
    info = json.loads(out)
    if not info.get("streams"):
        raise MediaError(f"no video stream in {p.name}")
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
    tags = {k: v for k, v in (s.get("tags", {}) | info.get("format", {}).get("tags", {})).items() if k not in boring}
    duration = float(info.get("format", {}).get("duration") or 0.0)
    frame_count = int(s.get("nb_frames") or 0) or int(round(duration * fps))
    res = dict(width=w, height=h, rotation=rotation, fps=fps, duration=duration, frame_count=frame_count,
               codec=s.get("codec_name", "?"), color_transfer=transfer,
               hdr=transfer in ("smpte2084", "arib-std-b67"), metadata=tags)
    _probe_cache[key] = res
    return res


def describe(c: dict) -> str:
    if c["kind"] == "photos":
        return f"{len(c['files'])} photo{'s' if len(c['files']) != 1 else ''}"
    pr = c.get("probe", {})
    rot = f" · rot {pr['rotation']}°" if pr.get("rotation") else ""
    return f"{pr.get('width')}×{pr.get('height')} · {pr.get('fps', 0):.2f} fps · {pr.get('duration', 0):.1f} s{rot}"
