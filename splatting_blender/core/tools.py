"""Locate external programs: the preference value if set, else PATH, else the repo's `tmp/` (dev setup)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

WINDOWS = sys.platform == "win32"
EXE = ".exe" if WINDOWS else ""


def repo_root() -> Path | None:
    """The source checkout when the add-on is linked from it (junction/symlink), else None."""
    here = Path(os.path.realpath(__file__))
    root = here.parents[2]  # <repo>/splatting_blender/core/tools.py
    return root if (root / "splatting_worker").is_dir() else None


def _repo_candidates(name: str) -> list[Path]:
    root = repo_root()
    if root is None:
        return []
    tmp = root / "tmp"
    if name == "colmap":
        return [tmp / "colmap" / "bin" / f"colmap{EXE}", tmp / "colmap" / f"colmap{EXE}"]
    if name in ("ffmpeg", "ffprobe"):
        return sorted(tmp.glob(f"ffmpeg/*/bin/{name}{EXE}")) + [tmp / "ffmpeg" / "bin" / f"{name}{EXE}"]
    if name == "python":
        return [tmp / "worker-venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")]
    return []


def find_tool(name: str, configured: str = "") -> str | None:
    """Absolute path of a tool or None. `configured` (from the preferences) wins when it exists."""
    if configured:
        p = Path(configured).expanduser()
        return str(p) if p.is_file() else None
    if name != "python":  # never pick up some random python from PATH for the worker
        found = shutil.which(name)
        if found:
            return found
    for c in _repo_candidates(name):
        if c.is_file():
            return str(c)
    return None
