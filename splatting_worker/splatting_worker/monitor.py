"""Hardware numbers sampled once a second while a job runs (BLENDER_PLAN.md §8, live hardware monitor).

GPU: `nvidia-smi` (ships with the NVIDIA driver on Windows and Linux). Process: psutil when installed.
Torch: allocator numbers when torch is already imported and CUDA is initialised. Every source is optional.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_GPU_FIELDS = ("utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw")
_nvidia_smi = shutil.which("nvidia-smi")


def gpu_stats(index: int = 0) -> dict | None:
    """One `nvidia-smi` sample for GPU `index`: utilisation %, memory MiB, °C, W. None when unavailable."""
    if not _nvidia_smi:
        return None
    try:
        out = subprocess.run(
            [_nvidia_smi, f"--query-gpu={','.join(_GPU_FIELDS)}", "--format=csv,noheader,nounits", "-i", str(index)],
            capture_output=True, text=True, timeout=5, creationflags=_NO_WINDOW,
        ).stdout.strip()
        vals = [v.strip() for v in out.split(",")]
        if len(vals) != len(_GPU_FIELDS):
            return None

        def num(v):
            try:
                return float(v)
            except ValueError:
                return None

        util, used, total, temp, power = (num(v) for v in vals)
        return dict(util=util, mem_used=used, mem_total=total, temp=temp, power=power)
    except (OSError, subprocess.SubprocessError):
        return None


def process_stats() -> dict:
    """RAM of this worker plus its children (COLMAP, ffmpeg) and of the whole machine, in MiB."""
    try:
        import psutil
    except ImportError:
        return {}
    me = psutil.Process(os.getpid())
    rss = 0
    for p in [me, *me.children(recursive=True)]:
        try:
            rss += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    vm = psutil.virtual_memory()
    return dict(rss=rss / 2**20, ram_used=(vm.total - vm.available) / 2**20, ram_total=vm.total / 2**20)


def torch_stats() -> dict:
    torch = sys.modules.get("torch")
    if torch is None:
        return {}
    try:
        if not torch.cuda.is_initialized():
            return {}
        return dict(
            torch_alloc=torch.cuda.memory_allocated() / 2**20,
            torch_peak=torch.cuda.max_memory_allocated() / 2**20,
        )
    except Exception:
        return {}


def dir_size_mb(path: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 2**20
