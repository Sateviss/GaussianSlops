"""`python -m splatting_worker --check`: report the worker environment as JSON (the add-on's Check setup).

Every item is {"ok": bool, "detail": str}. `--deep` also loads gsplat's CUDA kernels (the first time this
compiles them, which takes minutes).
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import re
import shutil
import subprocess
import sys

from . import PROTOCOL, __version__

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _first_line(args) -> str:
    out = subprocess.run(args, capture_output=True, text=True, timeout=60, creationflags=_NO_WINDOW)
    text = (out.stdout or out.stderr).strip()
    return text.splitlines()[0] if text else f"exit code {out.returncode}"


def _module(name: str) -> dict:
    try:
        m = importlib.import_module(name)
        return dict(ok=True, detail=str(getattr(m, "__version__", "?")))
    except Exception as e:  # noqa: BLE001
        return dict(ok=False, detail=f"{type(e).__name__}: {e}")


def _tool(name: str, path: str | None, args) -> dict:
    exe = path or shutil.which(name)
    if not exe:
        return dict(ok=False, detail="not found (set it in the preferences or put it on PATH)")
    try:
        return dict(ok=True, detail=_first_line([exe, *args]), path=exe)
    except Exception as e:  # noqa: BLE001
        return dict(ok=False, detail=f"{exe}: {e}", path=exe)


def check(colmap=None, ffmpeg=None, ffprobe=None, deep=False) -> dict:
    r: dict = {}
    r["worker"] = dict(ok=True, detail=f"splatting_worker {__version__}, protocol {PROTOCOL}", version=__version__, protocol=PROTOCOL)
    r["python"] = dict(ok=sys.version_info >= (3, 12), detail=f"{platform.python_version()} ({sys.executable})")
    for name in ("numpy", "scipy", "cv2", "pycolmap", "matplotlib", "psutil"):
        r[name] = _module(name)

    try:
        import torch

        cuda = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if cuda else "no CUDA device"
        r["torch"] = dict(ok=cuda, detail=f"{torch.__version__}, CUDA {torch.version.cuda}, {dev}")
    except Exception as e:  # noqa: BLE001
        r["torch"] = dict(ok=False, detail=f"{type(e).__name__}: {e}")
    r["transformers"] = _module("transformers")
    r["gsplat"] = _module("gsplat")
    if deep and r["gsplat"]["ok"]:
        try:
            from gsplat.cuda._backend import _C

            r["gsplat"]["detail"] += ", CUDA kernels loaded" if _C is not None else ", CUDA kernels missing"
            r["gsplat"]["ok"] = _C is not None
        except Exception as e:  # noqa: BLE001
            r["gsplat"] = dict(ok=False, detail=f"kernels: {type(e).__name__}: {e}")

    r["colmap"] = _tool("colmap", colmap, ["-h"])
    r["ffmpeg"] = _tool("ffmpeg", ffmpeg, ["-version"])
    r["ffprobe"] = _tool("ffprobe", ffprobe, ["-version"])
    r["nvidia-smi"] = _tool("nvidia-smi", None, ["--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])

    # The binary and pycolmap must be the same COLMAP version (database/model formats).
    m = re.search(r"COLMAP (\d+\.\d+(?:\.\d+)?)", r["colmap"].get("detail", ""))
    if m and r["pycolmap"]["ok"] and m.group(1) != r["pycolmap"]["detail"]:
        r["colmap"]["ok"] = False
        r["colmap"]["detail"] += f"  ≠ pycolmap {r['pycolmap']['detail']}: use the same COLMAP version"
    if m and r["colmap"]["ok"] and "with CUDA" not in r["colmap"]["detail"]:
        r["colmap"]["detail"] += "  (no CUDA: feature extraction/matching and PatchMatch will be slow)"
    return r


def main(argv) -> int:
    p = argparse.ArgumentParser(prog="splatting_worker --check")
    p.add_argument("--colmap")
    p.add_argument("--ffmpeg")
    p.add_argument("--ffprobe")
    p.add_argument("--deep", action="store_true")
    a = p.parse_args(argv)
    print(json.dumps(check(a.colmap, a.ffmpeg, a.ffprobe, a.deep), indent=1, ensure_ascii=False))
    return 0
