"""Add-on preferences: tool paths, data root, machine-wide performance defaults, Check setup."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import bpy

from .core.tools import find_tool

ADDON_ID = __package__

DEFAULT_VOCAB_TREE = (
    "https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin;"
    "vocab_tree_faiss_flickr100K_words256K.bin;96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc"
)

_DEFAULTS = dict(worker_python="", colmap="", ffmpeg="", ffprobe="", data_root="", model_cache="",
                 vocab_tree=DEFAULT_VOCAB_TREE,
                 max_cpu_jobs=2, gpu_index=0, threads=0, decoder_threads=0)

# Check setup runs the worker in a thread; the result lands here and is drawn by the preferences.
CHECK = dict(running=False, result=None, error="")


def prefs():
    """The preferences, or defaults when the add-on runs outside the add-on system (headless tests)."""
    addon = bpy.context.preferences.addons.get(ADDON_ID) if bpy.context else None
    return addon.preferences if addon else SimpleNamespace(**_DEFAULTS)


def tool(name: str) -> str | None:
    p = prefs()
    configured = {"python": p.worker_python, "colmap": p.colmap, "ffmpeg": p.ffmpeg, "ffprobe": p.ffprobe}[name]
    return find_tool(name, bpy.path.abspath(configured) if configured else "")


def model_cache() -> str | None:
    """Folder for downloaded AI model weights: the preference, else <repo>/tmp/models in a dev checkout, else
    None (Hugging Face's own cache in the user folder)."""
    from .core.tools import repo_root

    p = getattr(prefs(), "model_cache", "")
    if p:
        return bpy.path.abspath(p)
    root = repo_root()
    return str(root / "tmp" / "models") if root and (root / "tmp").is_dir() else None


def tool_paths() -> dict:
    return {**{n: tool(n) for n in ("colmap", "ffmpeg", "ffprobe")}, "models": model_cache()}


def perf_defaults() -> dict:
    p = prefs()
    return dict(gpu_index=p.gpu_index, threads=p.threads, decoder_threads=p.decoder_threads)


def _run_check():
    try:
        py = tool("python")
        if not py:
            raise RuntimeError("worker Python not found: set it in the preferences")
        args = [py, "-m", "splatting_worker", "--check"]
        for name, path in tool_paths().items():
            if path and name != "models":
                args += [f"--{name}", path]
        out = subprocess.run(args, capture_output=True, text=True, timeout=300,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if out.returncode != 0:
            raise RuntimeError((out.stderr or out.stdout).strip().splitlines()[-1] if (out.stderr or out.stdout).strip()
                               else f"exit code {out.returncode}")
        CHECK["result"], CHECK["error"] = json.loads(out.stdout), ""
    except Exception as e:  # noqa: BLE001
        CHECK["result"], CHECK["error"] = None, str(e)
    finally:
        CHECK["running"] = False


def _redraw_prefs():
    if CHECK["running"]:
        return 0.5
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "PREFERENCES":
                a.tag_redraw()
    return None


class SPLATTING_OT_check_setup(bpy.types.Operator):
    """Run the worker's environment check: Python packages, CUDA, COLMAP, ffmpeg"""

    bl_idname = "splatting.check_setup"
    bl_label = "Check Setup"

    def execute(self, context):
        if CHECK["running"]:
            return {"CANCELLED"}
        CHECK.update(running=True, result=None, error="")
        threading.Thread(target=_run_check, daemon=True).start()
        bpy.app.timers.register(_redraw_prefs, first_interval=0.5)
        return {"FINISHED"}


def _path_row(layout, p, prop, name):
    row = layout.row()
    row.prop(p, prop)
    found = tool(name)
    sub = layout.row()
    sub.alignment = "RIGHT"
    if getattr(p, prop):
        sub.label(text="" if found else "file not found", icon="NONE" if found else "ERROR")
    else:
        sub.label(text=f"auto: {found}" if found else "auto: not found", icon="CHECKMARK" if found else "ERROR")


class SplattingPreferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_ID

    worker_python: bpy.props.StringProperty(
        name="Worker Python", subtype="FILE_PATH",
        description="python executable of the worker environment (torch, pycolmap, gsplat, splatting_worker). "
        "Empty: <repo>/tmp/worker-venv")
    colmap: bpy.props.StringProperty(name="COLMAP", subtype="FILE_PATH",
                                     description="COLMAP binary (CUDA build). Empty: PATH")
    ffmpeg: bpy.props.StringProperty(name="ffmpeg", subtype="FILE_PATH", description="Empty: PATH")
    ffprobe: bpy.props.StringProperty(name="ffprobe", subtype="FILE_PATH", description="Empty: PATH")
    data_root: bpy.props.StringProperty(
        name="Data Root", subtype="DIR_PATH",
        description="Scene folder for .blend files that are not saved yet (saved files bake next to the .blend)")
    model_cache: bpy.props.StringProperty(
        name="Model Cache", subtype="DIR_PATH",
        description="Where AI model weights (Depth Anything) are downloaded to, once. Empty: <repo>/tmp/models in a "
                    "development checkout, else Hugging Face's cache in the user folder")
    vocab_tree: bpy.props.StringProperty(name="Vocab Tree", default=DEFAULT_VOCAB_TREE,
                                         description="COLMAP vocabulary tree: a file or COLMAP's url;name;sha256 URI")
    max_cpu_jobs: bpy.props.IntProperty(name="CPU Jobs at Once", default=2, min=1, max=16,
                                        description="CPU-only bakes running alongside the one GPU bake")
    gpu_index: bpy.props.IntProperty(name="GPU Index", default=0, min=0, max=15)
    threads: bpy.props.IntProperty(name="Threads", default=0, min=0, max=256, description="0 = automatic")
    decoder_threads: bpy.props.IntProperty(name="Decoder Threads", default=0, min=0, max=64,
                                           description="Video decoding threads, 0 = automatic")

    def draw(self, context):
        layout = self.layout
        col = layout.column()
        col.label(text="Programs", icon="TOOL_SETTINGS")
        _path_row(col, self, "worker_python", "python")
        _path_row(col, self, "colmap", "colmap")
        _path_row(col, self, "ffmpeg", "ffmpeg")
        _path_row(col, self, "ffprobe", "ffprobe")
        col.separator()
        col.prop(self, "data_root")
        col.prop(self, "vocab_tree")
        row = col.row()
        row.prop(self, "model_cache")
        if not self.model_cache:
            sub = row.row()
            sub.alignment = "RIGHT"
            sub.label(text=f"auto: {model_cache() or 'Hugging Face default'}")

        col.separator()
        col.label(text="Performance defaults (per machine, never change results)", icon="PREFERENCES")
        row = col.row(align=True)
        row.prop(self, "max_cpu_jobs")
        row.prop(self, "gpu_index")
        row = col.row(align=True)
        row.prop(self, "threads")
        row.prop(self, "decoder_threads")

        col.separator()
        row = col.row()
        row.operator(SPLATTING_OT_check_setup.bl_idname, icon="CHECKMARK")
        if CHECK["running"]:
            row.label(text="checking… (importing torch takes a few seconds)")
        draw_check_result(col)


def draw_check_result(layout):
    if CHECK["error"]:
        layout.label(text=CHECK["error"], icon="ERROR")
    res = CHECK["result"]
    if not res:
        return
    box = layout.box()
    for name, item in res.items():
        row = box.row()
        row.label(text=name, icon="CHECKMARK" if item.get("ok") else "ERROR")
        row.label(text=str(item.get("detail", ""))[:140])


CLASSES = [SPLATTING_OT_check_setup, SplattingPreferences]


def scene_dir() -> Path:
    """Folder that holds this scene's bakes: the .blend's folder, else <data root>/untitled."""
    if bpy.data.filepath:
        return Path(bpy.data.filepath).parent
    root = prefs().data_root
    return Path(bpy.path.abspath(root)) / "untitled" if root else Path(bpy.app.tempdir) / "splatting_untitled"
