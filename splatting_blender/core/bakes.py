"""Bake folders on disk (BLENDER_PLAN.md §3–4).

<scene>/bakes/<node type>/<hash>/          finished bake (result.json present)
<scene>/bakes/<node type>/<hash>.partial/  running, failed (error.json) or cancelled (resumable) bake
<scene>/history.jsonl                      one line per finished/failed bake
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

_json_cache: dict[str, tuple[int, dict]] = {}


def read_json_cached(path: Path) -> dict | None:
    """Read a small JSON file, re-reading only when its mtime changes."""
    try:
        m = path.stat().st_mtime_ns
    except OSError:
        return None
    key = str(path)
    hit = _json_cache.get(key)
    if hit and hit[0] == m:
        return hit[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    _json_cache[key] = (m, data)
    return data


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


class BakeStore:
    def __init__(self, scene_dir: Path):
        self.scene_dir = Path(scene_dir)
        self.root = self.scene_dir / "bakes"

    def final_dir(self, node_type: str, h: str) -> Path:
        return self.root / node_type / h

    def partial_dir(self, node_type: str, h: str) -> Path:
        return self.root / node_type / f"{h}.partial"

    def result(self, node_type: str, h: str) -> dict | None:
        r = read_json_cached(self.final_dir(node_type, h) / "result.json")
        return r if r and r.get("ok") else None

    def error(self, node_type: str, h: str) -> dict | None:
        return read_json_cached(self.partial_dir(node_type, h) / "error.json")

    def exists(self, node_type: str, h: str) -> bool:
        return (self.final_dir(node_type, h) / "result.json").is_file()

    def free(self, node_type: str, h: str) -> None:
        for d in (self.final_dir(node_type, h), self.partial_dir(node_type, h)):
            for i in range(20):  # a just-killed worker's files close a moment later on Windows
                if not d.exists():
                    break
                try:
                    shutil.rmtree(d)
                except PermissionError:
                    if i == 19:
                        raise
                    time.sleep(0.1 * (i + 1))

    def append_history(self, record: dict) -> None:
        self.scene_dir.mkdir(parents=True, exist_ok=True)
        record = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), **record)
        with open(self.scene_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def all_bakes(self) -> list[tuple[str, str, Path]]:
        """(node type, hash or hash.partial, folder) for every bake folder on disk."""
        out = []
        if not self.root.is_dir():
            return out
        for t in sorted(self.root.iterdir()):
            if t.is_dir() and not t.name.startswith("_"):
                out += [(t.name, d.name, d) for d in sorted(t.iterdir()) if d.is_dir()]
        return out

    def orphans(self, referenced: set[tuple[str, str]]) -> list[dict]:
        """Bake folders that no node references (neither its current hash nor its last baked one)."""
        out = []
        for node_type, name, d in self.all_bakes():
            h = name.removesuffix(".partial")
            if (node_type, h) not in referenced:
                out.append(dict(node_type=node_type, name=name, path=str(d), size=dir_size(d)))
        return out
