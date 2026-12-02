# GaussianSlops: phone video → COLMAP → Gaussian splats, in Blender

A Blender 5.3 add-on that turns the S25 capture pipeline into a node tree. Every step is a node; slow
steps are **baked** (run once in a worker process, cached on disk next to the `.blend`, marked stale when
an input or setting changes). Design: [`BLENDER_PLAN.md`](BLENDER_PLAN.md) (node tree drawing: [`docs/BLENDER_NODES.html`](docs/BLENDER_NODES.html)). The marimo notebooks in
`notebooks/` are the reference implementation the nodes are ported from (not maintained).

## Layout

| Path | What |
|---|---|
| `splatting_blender/` | The Blender extension (id `splatting`): node tree, nodes, bake engine, viewer. Uses only `bpy`, `numpy`, stdlib. |
| `splatting_blender/core/` | bpy-free pieces: hashing, media scanning, frame picking, bake folders, job queue. |
| `splatting_worker/` | Python package for the worker env: `python -m splatting_worker <job.json>`, one entry point per baked node. |
| `tests/` | `test_core.py` (pytest, worker env) and `blender_smoke.py` (headless Blender end-to-end). |
| `tools/` | `build_gsplat.ps1` (gsplat for Windows), `dev_install.py` (link the add-on into Blender), `demo.py` (headed demo). |
| `tmp/` | Local tools, ignored by git: COLMAP, ffmpeg, the worker venv. |

## Status

Milestones from the plan (§10):

- [x] **M0 setup**: extension skeleton, preferences (tool paths with auto-detection, perf defaults), Check setup, worker package, worker env on Windows (torch, pycolmap, transformers).
- [x] **M1 bake engine**: Media → Frame scores → Pick frames → Write frames → Viewer. Merkle hashes, missing/stale/queued/running/baked/failed states, node colours, dependency-ordered baking, one GPU job + N CPU jobs, cancel (kills the process tree), logs, history, orphaned bakes, live GPU/RAM monitor (node, sidebar, status bar).
- [x] **Parameters and utilities**: numeric node settings are input sockets (typed in, or linked like shader sockets); utility nodes Value, Integer, Boolean, Math, Clamp, Map Range, Compare, Boolean Math, Switch, Float to Integer. A linked value hashes like the same typed value.
- [x] **gsplat CUDA kernels on Windows**: gsplat 1.6.0 from the commit of gsplat PR #1055 (CUDA 13 + MSVC fixes, unmerged upstream), built by `tools/build_gsplat.ps1`; `tests/test_gsplat.py` renders and backpropagates on the GPU. The 1.5.3 release fails to link with torch 2.15 + CUDA 13.5 + MSVC 14.52 (LNK2001 on its explicitly instantiated `launch_*` templates).
- [ ] M2 SfM · M3 model editing · M4 rasters & masks · M5 dense · M6 splats · M7 polish · M8 4D points · M9 4D splats

## Setup (Windows)

1. **Tools** in `tmp/` (or anywhere, set in the preferences):
   - COLMAP 4.2.1 CUDA build: `colmap-x64-windows-cuda.zip` from the COLMAP 4.2.1 GitHub release → `tmp/colmap/`
   - ffmpeg: a win64 GPL build from the FFmpeg-Builds GitHub releases → `tmp/ffmpeg/`
2. **Worker env** (Python 3.12–3.14; pycolmap 4.2.1 has no wheels past 3.14):
   ```powershell
   py install 3.14
   py -V:3.14 -m venv tmp\worker-venv
   tmp\worker-venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
   tmp\worker-venv\Scripts\python -m pip install -e splatting_worker transformers ninja pytest
   ```
3. **gsplat** (needs Visual Studio Build Tools with the C++ workload and the CUDA Toolkit; about 20 minutes on 8 cores):
   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\build_gsplat.ps1 -Git https://github.com/kyo-zzz/gsplat.git -Ref 8c33ba2aa4b1283376b679af397ee373d1f4c80e
   ```
4. **Add-on**: `blender --python tools/dev_install.py` links `splatting_blender/` into Blender's
   `user_default` extensions repository and enables it, so edits in the checkout are live after a restart.
   Then *Preferences → Add-ons → Splatting → Check setup*.

Paths left empty in the preferences are found on PATH, then in this checkout's `tmp/`.

## Use

Save the `.blend` in the scene folder (bakes go to `<scene>/bakes/<node type>/<hash>/`), open a
*Splatting* node editor, *Add → New frames tree* (or add nodes from the Add menu), pick the media on the
Media node and press **Bake** on Write frames: everything upstream that is missing bakes first. The
sidebar's *Splatting* tab lists running bakes with GPU/RAM numbers and finds orphaned bake folders.

Headed demo on the sample scene (opens the window, builds the tree, starts the bake, stays open):

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" sample\project.blend --python tools\demo.py -- sample\scene\scene_day\samsung_s25
```

## Tests

```powershell
tmp\worker-venv\Scripts\python -m pytest tests
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python tests\blender_smoke.py -- <empty work dir> <video or folder>
```
