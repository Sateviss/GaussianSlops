"""Job queue: one worker subprocess per bake, one GPU job at a time, a few CPU jobs alongside.

bpy-free. The add-on calls `tick()` from a `bpy.app.timers` callback (or in a loop when running headless).
A job is created with a `prepare` callback that is called only when the job starts, after its upstream
jobs finished, so it sees their outputs (the "make" behaviour of Bake, BLENDER_PLAN.md §3).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .bakes import read_json_cached

WINDOWS = sys.platform == "win32"
ACTIVE = ("queued", "running")


@dataclass(eq=False)
class Job:
    key: tuple
    label: str
    gpu: bool
    deps: set
    prepare: Callable[[], dict]
    state: str = "queued"  # queued, running, done, failed, cancelled
    node_type: str = ""
    hash: str = ""
    out_dir: Path | None = None
    final_dir: Path | None = None
    proc: subprocess.Popen | None = None
    log_file: object = None
    progress: dict = field(default_factory=dict)
    samples: list = field(default_factory=list)  # (elapsed, gpu util, vram used) for the sparkline
    error: str = ""
    queued_at: float = field(default_factory=time.time)
    started: float = 0.0
    finished: float = 0.0

    @property
    def active(self) -> bool:
        return self.state in ACTIVE


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if WINDOWS:
            # The worker may have started COLMAP/ffmpeg; /T takes the whole tree.
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


def _move_dir(src: Path, dst: Path) -> None:
    """Rename partial → final; Windows refuses while a file inside is still open, so retry briefly."""
    if dst.exists():  # someone baked the same hash meanwhile: keep theirs
        shutil.rmtree(src, ignore_errors=True)
        return
    for i in range(20):
        try:
            os.rename(src, dst)
            return
        except PermissionError:
            time.sleep(0.1 * (i + 1))
    os.rename(src, dst)


class JobManager:
    def __init__(self, on_finished: Callable[[Job], None] | None = None):
        self.jobs: list[Job] = []
        self.on_finished = on_finished
        self.max_cpu_jobs = 2
        self.revision = 0

    # ---- queries -----------------------------------------------------------------------------
    def find(self, key) -> Job | None:
        """The active (queued/running) job for a node, if any."""
        for j in self.jobs:
            if j.key == key and j.active:
                return j
        return None

    def last(self, key) -> Job | None:
        for j in reversed(self.jobs):
            if j.key == key:
                return j
        return None

    def active(self) -> list[Job]:
        return [j for j in self.jobs if j.active]

    @property
    def busy(self) -> bool:
        return any(j.active for j in self.jobs)

    # ---- changes -----------------------------------------------------------------------------
    def enqueue(self, key, label: str, gpu: bool, deps: set, prepare: Callable[[], dict]) -> Job:
        j = self.find(key)
        if j:
            return j
        j = Job(key=key, label=label, gpu=gpu, deps=set(deps), prepare=prepare)
        self.jobs.append(j)
        self.revision += 1
        return j

    def cancel(self, key) -> bool:
        j = self.find(key)
        if not j:
            return False
        self._end(j, "cancelled", "cancelled")
        return True

    def cancel_all(self) -> None:
        for j in self.active():
            self._end(j, "cancelled", "cancelled")

    def forget_finished(self, older_than: float = 0.0) -> None:
        now = time.time()
        self.jobs = [j for j in self.jobs if j.active or now - j.finished < older_than]
        self.revision += 1

    def _end(self, j: Job, state: str, error: str = "") -> None:
        if j.proc is not None:
            _kill_tree(j.proc)
            try:
                j.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if j.log_file:
            try:
                j.log_file.close()
            except OSError:
                pass
            j.log_file = None
        j.state, j.error, j.finished = state, error, time.time()
        self.revision += 1
        if self.on_finished:
            self.on_finished(j)

    # ---- the loop ----------------------------------------------------------------------------
    def tick(self) -> bool:
        rev = self.revision
        for j in [j for j in self.jobs if j.state == "running"]:
            self._poll(j)
        self._cascade_failures()
        self._start_ready()
        return self.revision != rev

    def _poll(self, j: Job) -> None:
        prog = read_json_cached(j.out_dir / "progress.json") if j.out_dir else None
        if prog and prog is not j.progress:
            j.progress = prog
            gpu = prog.get("gpu") or {}
            j.samples.append((prog.get("elapsed", 0.0), gpu.get("util"), gpu.get("mem_used")))
            del j.samples[:-120]
            self.revision += 1
        rc = j.proc.poll()
        if rc is None:
            return
        if j.log_file:
            j.log_file.close()
            j.log_file = None
        if rc == 0 and (j.out_dir / "result.json").is_file():
            try:
                _move_dir(j.out_dir, j.final_dir)
            except OSError as e:
                j.proc = None
                self._end(j, "failed", f"could not finalise the bake folder: {e}")
                return
            j.proc = None
            self._end(j, "done")
        else:
            err = read_json_cached(j.out_dir / "error.json") or {}
            j.proc = None
            self._end(j, "failed", err.get("error") or f"worker exit code {rc} (see log)")

    def _dep_states(self, j: Job) -> list[str]:
        out = []
        for d in j.deps:
            dj = self.last(d)
            out.append(dj.state if dj else "done")  # not in the queue = already baked
        return out

    def _cascade_failures(self) -> None:
        for j in self.jobs:
            if j.state == "queued" and any(s in ("failed", "cancelled") for s in self._dep_states(j)):
                self._end(j, "cancelled", "an upstream bake failed or was cancelled")

    def _start_ready(self) -> None:
        running = [j for j in self.jobs if j.state == "running"]
        gpu_busy = any(j.gpu for j in running)
        cpu_count = sum(1 for j in running if not j.gpu)
        for j in self.jobs:
            if j.state != "queued" or any(s != "done" for s in self._dep_states(j)):
                continue
            if j.gpu and gpu_busy:
                continue
            if not j.gpu and cpu_count >= self.max_cpu_jobs:
                continue
            try:
                self._spawn(j)
            except Exception as e:  # noqa: BLE001 - shown on the node
                self._end(j, "failed", str(e) or type(e).__name__)
                continue
            if j.state == "running":
                gpu_busy |= j.gpu
                cpu_count += 0 if j.gpu else 1

    def _run_inline(self, j: Job, prep: dict) -> None:
        """`prep["run"](out_dir)` → {outputs, info}, written as result.json like a worker's (error.json on failure)."""
        import traceback

        j.state, j.started, j.progress, j.samples = "running", time.time(), {}, []
        try:
            ret = prep["run"](j.out_dir) or {}
            result = dict(ok=True, node_type=j.node_type, hash=j.hash, settings=prep["spec"].get("settings", {}),
                          outputs=ret.get("outputs", {}), info=ret.get("info", {}),
                          timings=dict(total=time.time() - j.started), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
            (j.out_dir / "result.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - shown on the node
            if j.log_file:
                j.log_file.write(traceback.format_exc())
            (j.out_dir / "error.json").write_text(json.dumps(dict(ok=False, error=str(e) or type(e).__name__)),
                                                  encoding="utf-8")
            if j.log_file:
                j.log_file.close()
                j.log_file = None
            self._end(j, "failed", str(e) or type(e).__name__)
            return
        if j.log_file:
            j.log_file.close()
            j.log_file = None
        _move_dir(j.out_dir, j.final_dir)
        self._end(j, "done")

    def _spawn(self, j: Job) -> None:
        prep = j.prepare()
        if prep.get("skip") or (Path(prep["final_dir"]) / "result.json").is_file():  # baked by the time it was its turn
            self._end(j, "done")
            return
        twin = next((o for o in self.jobs if o is not j and o.state == "running"
                     and (o.node_type, o.hash) == (prep["node_type"], prep["hash"])), None)
        if twin:  # another node with the same settings is baking this very folder: wait for it, then reuse it
            j.deps.add(twin.key)
            self.revision += 1
            return
        j.node_type, j.hash = prep["node_type"], prep["hash"]
        j.out_dir, j.final_dir = Path(prep["out_dir"]), Path(prep["final_dir"])
        j.out_dir.mkdir(parents=True, exist_ok=True)
        for stale in ("result.json", "error.json", "progress.json"):
            (j.out_dir / stale).unlink(missing_ok=True)
        job_json = j.out_dir / "job.json"
        job_json.write_text(json.dumps(prep["spec"], indent=1, default=str), encoding="utf-8")
        j.log_file = open(j.out_dir / "log.txt", "a", encoding="utf-8")
        j.log_file.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} bake {j.node_type} {j.hash}\n")
        j.log_file.flush()
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
        env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **prep.get("env", {}))
        if prep.get("run"):  # a bake that runs in Blender itself (main thread, from the timer): no worker
            self._run_inline(j, prep)
            return
        kw = {}
        if WINDOWS:
            kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True
        j.proc = subprocess.Popen(
            [prep["python"], "-m", "splatting_worker", str(job_json)],
            stdout=j.log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(j.out_dir), env=env, **kw,
        )
        j.state, j.started, j.progress, j.samples = "running", time.time(), {}, []
        self.revision += 1
