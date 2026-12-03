# GaussianSlops: video/photo -> COLMAP -> Gaussian splats, in Blender

A Blender 5.3 add-on that turns videos and photos of a place into COLMAP cameras, point clouds and Gaussian splats, as a node tree. Every step is a node; slow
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
- [x] **M1 bake engine**: Media (Videos + Photos) → Frame Scores (Video Frames + Sharpness) → Pick Frames (bake writes the picked frames) → Combine Frames (+ photos) → Viewer. Merkle hashes (per output), missing/stale/queued/running/baked/failed states, node colours, dependency-ordered baking, one GPU job + N CPU jobs, cancel (kills the process tree), logs, history, orphaned bakes, live GPU/RAM monitor (node, sidebar, status bar).
- [x] **Parameters and utilities**: numeric node settings are input sockets (typed in, or linked like shader sockets); utility nodes Value, Integer, Boolean, Math, Clamp, Map Range, Compare, Boolean Math, Switch, Float to Integer. A linked value hashes like the same typed value. Tooltips on every socket and setting.
- [x] **Arrays**: one number per element of a domain (Sharpness per decoded frame); the math nodes work on them per element (diamond sockets), Rolling Statistic over neighbours; arrays of different data refuse to mix. The blur test is built from them (Sharpness ≥ 0.6 × Rolling Median → Pick Frames' Selection).
- [x] **Viewer plots and Transform Frames**: the Viewer takes any number of links and plots Arrays with matplotlib (in the worker's Python, in the background), stacked one panel per array; Transform Frames crops, flips, rotates in quarter turns and scales frames (baked JPEGs).
- [x] **gsplat CUDA kernels on Windows**: gsplat 1.6.0 from the commit of gsplat PR #1055 (CUDA 13 + MSVC fixes, unmerged upstream), built by `tools/build_gsplat.ps1`; `tests/test_gsplat.py` renders and backpropagates on the GPU. The 1.5.3 release fails to link with torch 2.15 + CUDA 13.5 + MSVC 14.52 (LNK2001 on its explicitly instantiated `launch_*` templates).
- [x] **M2 SfM, first part**: Attach Intrinsics (camera model + start focal per chain) → Features (COLMAP `feature_extractor`, one call and one camera per capture, DSP-SIFT on by default) → Match (copy of the database; COLMAP's sequential + loop detection, exhaustive or vocab-tree matcher; match-matrix plot) → Global Mapper or Incremental Mapper (largest model kept, health numbers on the node: registered share, reprojection error, track length, focal per capture vs its start). The Viewer shows Cameras as frustums and Points as a native point cloud in the 3D viewport. Detect EXIF reads the photos' focal (Pillow) and splits photo captures by device + size; Attach Intrinsics can take the focal From EXIF, and Transform Frames keeps it in step with its crop/scale, in the link and in the EXIF it writes into its frames. The Viewer's Show Frame Attributes writes a frame's capture, size, time, EXIF and intrinsics over the image. Pick Frames, Transform Frames and Resize Frames (one long side, or W × H with crop to fill, never enlarging) write JPEG or lossless PNG. Still to come in M2: pair nodes, a Model Stats node.
- [x] **M3, first part**: Point Attributes (reprojection error, view count and triangulation angle, stored with the mapper's points and read instantly from any Points, filtered ones included) and Distance to Cameras (distance outside the camera area, for any Points), as Arrays on the Points → Compare / Boolean Math → Filter Points (instant, chains); Set Point Colour (one colour, or per point from a vector Array); vector Arrays with Combine XYZ, Separate XYZ and Vector Math; Array Statistic (mean, median, min, max, percentile, … of an Array, whole or per group); Float Curve (Blender's curve editor on numbers or Arrays); the Viewer shows exactly the points it is given, colours them by a linked Array on request, and puts its objects back in place on every refresh.
- [x] **Find Lost Cameras**: Jump (from the neighbouring frames of the same video, as a share of the scene size) and Points Seen (from the points' tracks), as Arrays on the Cameras, one group per capture, instant.
- [x] **Register Images, Detect Markers, Align, Scale**: Register Images drops the selected frames (e.g. Find Lost Cameras → Compare) and registers them again plus any frame no model has, kept poses fixed (pycolmap, CPU). Detect Markers finds ArUco tags in every frame and triangulates their corners; the Viewer labels them by id. Align (an Empty you place and turn, or one or more markers) and Scale (printed marker size, or a factor) take any of Cameras, Points and Markers and change only the coordinates the links carry: instant, nothing rewritten. The Viewer draws markers as red corner brackets with a "#id".
- [x] **Hand edits of the camera set**: the Viewer's Look Through Camera (a Blender camera at the shown frame, COLMAP intrinsics, the original image as background) and Show Frustums; Pick Cameras (typed frame numbers, frustums selected in Edit Mode, or the shown frame) → Register Images, which can also Only Remove them.
- [x] **Triangulate and Bundle Adjust**: COLMAP's point triangulator with every pose fixed (from scratch or extending the tracks), and a whole-model bundle adjustment (poses, focal, principal point, distortion by switch; robust loss; gauge fixed so Align / Scale still fit; Ceres' direct solver above 1000 frames, ≈ 4× faster there).
- [x] **Select Cameras**: an instant subset of the frames (a Selection, captures, every N-th, invert) as a kept-frame mask that the Viewer and every node reading Cameras honour; baked nodes work on the model with only those frames.
- [ ] M2 rest · M3 rest (mirrors, shapes) · M4 rasters & masks · M5 dense · M6 splats · M7 polish · M8 4D points · M9 4D splats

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
   Then *Preferences → Add-ons → Splatting → Check Setup*.

Paths left empty in the preferences are found on PATH, then in this checkout's `tmp/`.

## Use

Save the `.blend` in the scene folder (bakes go to `<scene>/bakes/<node type>/<hash>/`), open a
*Splatting* node editor, *Add → New Frames Tree* (or add nodes from the Add menu), pick the media on the
Media node and press **Bake** on Pick Frames or on the Mapper: everything upstream that is missing bakes first.
COLMAP reads all frames from one folder: Features links each capture's frame folder into its bake (directory
junctions on NTFS, symlinks elsewhere); on drives without links (exFAT, FAT) it copies the frames there once. The
sidebar's *Splatting* tab lists running bakes with GPU/RAM numbers and finds orphaned bake folders.

Headed demo on the sample scene (opens the window, builds the tree, starts the bake, stays open; `--sparse` adds
the COLMAP chain and a 3D viewport):

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" sample\project.blend --python tools\demo.py -- sample\scene\<capture day>\<device>
```

## Tests

```powershell
tmp\worker-venv\Scripts\python -m pytest tests
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python tests\blender_smoke.py -- tmp\smoke sample\smoke_media
```

The smoke test takes a work dir (wiped first) and a media file or folder. `sample\smoke_media` holds a 30 s piece
of a real capture plus a few of its photos, so the run takes about half a minute instead of minutes. Cut it from
any phone video with a stream copy (no re-encode, keeps the rotation tag), then copy 2–3 photos next to it:

```powershell
ffmpeg -ss 60 -i <your video>.mp4 -t 30 -c copy -map_metadata 0 sample\smoke_media\clip_30s.mp4
```
