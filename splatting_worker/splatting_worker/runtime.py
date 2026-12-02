"""Job runtime: reads job.json, runs the node's function, writes progress.json and result.json.

Folder protocol (the add-on owns the folder; the worker only writes into it):
    job.json       written by the add-on: node type, hash, settings, perf, input handles, tools
    log.txt        the worker's stdout+stderr (redirected by the add-on)
    progress.json  rewritten about once a second: fraction, message, ETA, hardware numbers
    result.json    written last on success: outputs (handle data), info, timings, versions
    error.json     written on failure instead of result.json
Paths inside outputs are relative to the output folder, so the folder can be renamed/moved.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

from . import PROTOCOL, __version__, monitor

NODES: dict[str, Callable[["Job"], dict]] = {}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def node(node_type: str):
    """Register a worker entry point for a node type (the add-on's `node_type` string)."""

    def deco(fn):
        NODES[node_type] = fn
        return fn

    return deco


class JobError(Exception):
    """A failure with a message meant for the user (shown on the node), no traceback needed."""


def write_json(path: Path, data) -> None:
    """Write via a temp file and an atomic replace; retry briefly if a reader holds the file (Windows)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


class Progress:
    """Thread-safe progress reporter. The job calls `set`/`advance`; a background thread writes
    progress.json once per `interval` with an ETA and hardware numbers."""

    def __init__(self, path: Path, gpu_index: int = 0, interval: float = 1.0):
        self.path = Path(path)
        self.gpu_index = gpu_index
        self.interval = interval
        self.fraction = 0.0
        self.message = ""
        self.done = 0
        self.total = 0
        self.extra: dict = {}
        self.watch_dirs: list[Path] = []
        self.t0 = time.time()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set(self, fraction: float | None = None, message: str | None = None, total: int | None = None, **extra):
        with self._lock:
            if total is not None:
                self.total, self.done = int(total), 0
            if fraction is not None:
                self.fraction = max(0.0, min(1.0, float(fraction)))
            if message is not None:
                self.message = message
            self.extra.update(extra)

    def advance(self, n: int = 1):
        with self._lock:
            self.done += n
            if self.total:
                self.fraction = min(1.0, self.done / self.total)

    def snapshot(self) -> dict:
        with self._lock:
            f, msg, extra = self.fraction, self.message, dict(self.extra)
            done, total = self.done, self.total
        elapsed = time.time() - self.t0
        eta = elapsed * (1 - f) / f if f > 0.01 else None
        snap = dict(fraction=f, message=msg, done=done, total=total, elapsed=elapsed, eta=eta, updated=time.time(), **extra)
        gpu = monitor.gpu_stats(self.gpu_index)
        if gpu:
            snap["gpu"] = gpu
        snap.update(monitor.process_stats())
        snap.update(monitor.torch_stats())
        if self.watch_dirs:
            snap["disk_mb"] = sum(monitor.dir_size_mb(d) for d in self.watch_dirs if d.exists())
        return snap

    def flush(self):
        try:
            write_json(self.path, self.snapshot())
        except OSError:
            pass

    def _run(self):
        while not self._stop.wait(self.interval):
            self.flush()

    def start(self):
        self.flush()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.flush()


class Job:
    """Everything a node function needs: settings, perf knobs, inputs, output folder, tools, progress."""

    def __init__(self, job_path: Path):
        self.job_path = Path(job_path)
        self.spec = json.loads(self.job_path.read_text(encoding="utf-8"))
        if self.spec.get("protocol") != PROTOCOL:
            raise JobError(f"job protocol {self.spec.get('protocol')} != worker protocol {PROTOCOL}: update the worker")
        self.node_type: str = self.spec["node_type"]
        self.hash: str = self.spec["hash"]
        self.settings: dict = self.spec.get("settings", {})
        self.perf: dict = self.spec.get("perf", {})
        self.inputs: dict = self.spec.get("inputs", {})
        self.plan: dict = self.spec.get("plan", {})  # work decided by the add-on (BLENDER_PLAN.md §3)
        self.tools: dict = self.spec.get("tools", {})
        self.out_dir = Path(self.spec["out_dir"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.progress = Progress(self.out_dir / "progress.json", gpu_index=int(self.perf.get("gpu_index", 0) or 0))

    def input(self, name: str, required: bool = True):
        h = self.inputs.get(name)
        if required and (h is None or h == []):
            raise JobError(f"input '{name}' is not connected")
        return h

    def tool(self, name: str) -> str:
        """Path of an external tool (colmap, ffmpeg, ffprobe): from the add-on preferences, else PATH."""
        p = self.tools.get(name) or shutil.which(name)
        if not p:
            raise JobError(f"'{name}' not found: set it in the add-on preferences")
        return p

    def run_tool(self, args: list, on_line: Callable[[str], None] | None = None, cwd=None) -> None:
        """Run an external tool; its output goes line by line into our log (and to `on_line`)."""
        args = [str(a) for a in args]
        print("$", subprocess.list2cmdline(args), flush=True)
        proc = subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1, cwd=cwd, creationflags=_NO_WINDOW,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            if on_line:
                on_line(line.rstrip("\n"))
        sys.stdout.flush()
        if proc.wait() != 0:
            raise JobError(f"{Path(args[0]).name} failed with exit code {proc.returncode} (see log)")


def versions() -> dict:
    v = dict(worker=__version__, python=platform.python_version())
    for mod in ("numpy", "cv2", "pycolmap", "torch", "gsplat"):
        m = sys.modules.get(mod)
        if m is not None:
            v[mod] = getattr(m, "__version__", "?")
    return v


def run_job(job_path) -> int:
    job_path = Path(job_path)
    out_dir = job_path.parent
    t0 = time.time()
    job = None
    try:
        # Imported here so `--check` works even when a node module's dependency is missing.
        from . import nodes  # noqa: F401  (registers NODES)

        job = Job(job_path)
        fn = NODES.get(job.node_type)
        if fn is None:
            raise JobError(f"worker has no node type '{job.node_type}': update the worker package")
        print(f"[splatting_worker {__version__}] {job.node_type} {job.hash}", flush=True)
        job.progress.start()
        ret = fn(job) or {}
        job.progress.set(fraction=1.0, message="done")
        result = dict(
            ok=True,
            protocol=PROTOCOL,
            node_type=job.node_type,
            hash=job.hash,
            settings=job.settings,
            input_hashes={k: _hashes(v) for k, v in job.inputs.items()},
            outputs=ret.get("outputs", {}),
            info=ret.get("info", {}),
            images=ret.get("images", []),
            timings=dict(total=time.time() - t0, **ret.get("timings", {})),
            versions=versions(),
            finished=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        write_json(out_dir / "result.json", result)
        return 0
    except BaseException as e:  # noqa: BLE001 - report everything, including KeyboardInterrupt
        user_error = isinstance(e, JobError)
        if not user_error:
            traceback.print_exc()
        else:
            print(f"ERROR: {e}", file=sys.stderr, flush=True)
        write_json(out_dir / "error.json", dict(
            ok=False, error=str(e) or type(e).__name__, type=type(e).__name__,
            traceback=None if user_error else traceback.format_exc(), elapsed=time.time() - t0,
        ))
        return 1
    finally:
        if job is not None:
            job.progress.stop()


def _hashes(v):
    if isinstance(v, list):
        return [h.get("hash") if isinstance(h, dict) else None for h in v]
    return v.get("hash") if isinstance(v, dict) else None
