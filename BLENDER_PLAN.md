# Blender plugin: plan

The design of the video/photos → COLMAP → Gaussian splat pipeline as a **Blender 5.3 add-on**: every step
is a node in a custom node editor, and nodes can be **baked** (run once, cached on disk, marked stale when an
input or setting changes). Written for a future agent; what is built so far is listed in `README.md` (Status).

**End goal (shapes the whole design):** build a static scene once (sparse model, dense points, splats), then
**add brand-new videos later, place them quickly using the scene's geometry, and produce animated splats, or at
least animated point clouds, of what moves in them.** The static pipeline (§7) is the reference; §13 adds the
time dimension. Design every link and node so it can carry time where it makes sense.

Read first:
- `CLAUDE.md`: machine, ground rules, and the **lessons from real captures** (measured numbers).
  Most still apply; the ones the plugin must keep are repeated in §9 below.
- `notebooks/*.py`: the marimo notebooks are the **reference implementation**. They were a step for
  figuring out how the pipeline works and are not kept in sync with the plugin, but every algorithm
  below exists there as a function (names given per node). Port from them; don't reinvent.
- `docs/colmap_settings_conversation.md`: history of the COLMAP settings ("chat §N").

Ground rules that still hold: ask before installing packages; prefer built-in COLMAP / Blender / library
features over custom machinery; when something is hard or needs custom code, explain why and offer the
built-in options first; the user tests on their own captures (don't synthesize test videos).

---

## 1. Decisions

| # | Topic | Decision |
|---|---|---|
| 1 | Platform & COLMAP | Runs natively on **Windows and Linux** (no WSL bridge). COLMAP = a **COLMAP binary chosen in the add-on preferences** (CUDA build), called as a subprocess. `pycolmap` (the normal CPU wheel, same COLMAP version as the binary) is used inside workers for model I/O, camera math, pair generation and small operations. |
| 2 | Notebooks | Not maintained. The plugin replaces them; they stay in the repo as reference code. |
| 3 | Existing data | **No compatibility** with the notebooks' folder layout or hashes. Use the most efficient layout for the plugin (§4). |
| 4 | Blender | **5.3+ only** (installed). Native 3D Gaussian splat import/render, PointCloud data-block. |
| 5 | Settings storage | The **.blend is the source of truth** (node settings, mirror planes, cut-out shapes, masks). Each bake writes the settings it used next to its result for the worker. |
| 6 | Files | **One .blend per scene**, saved in the scene folder. |
| 7 | Mask space | Masks drawn on **undistorted frames** out of the box; raw-frame masks supported through the raster-space design (§6). |
| 8 | Matching DB | Match **copies the database** from Features for every match setting, so Match is bakeable on its own, and drops the descriptors from its copy afterwards (≈ 1 KB per keypoint, ≈ 7 GB for 7000 frames; the mappers need only keypoints and matches). |
| 9 | Granularity | Fine-grained nodes (Features ≠ Match, Prompt depth ≠ fusion, score ≠ filter, …), see §7. |
| 10 | Concurrency | One **GPU job at a time** in a queue; CPU-only jobs may run alongside. |
| 11 | ArUco picking | A panel listing detected tags (checkbox + thumbnail); clicking one shows the frame in the Image Editor. |
| 12 | Plots | Workers render charts to PNG (shown in the Image Editor); key numbers in the node's side panel. |
| 13 | Training preview | Render vs photo in the Image Editor every few seconds; splat snapshot into the viewport on demand (native splats render slowly). |
| 14 | Link types | **Cameras** and **Points** are separate link types (no combined "model" link). |
| 15 | Masks | First-class **Masks** link; generated (mirror, shape), drawn (Blender's built-in **Mask** data-blocks), or imported; attached with an **Apply masks** node; a general **Undistort** node accepts frames, depth maps and masks. |
| 16 | Inputs | No "Scene" node. One **Media** node per input (a file or a directory) with two outputs: **Videos** (→ Frame Scores → Pick Frames, whose bake writes the picked frames) and **Photos** (already Frames, no picking). **Detect EXIF** and **Attach Intrinsics** act on **Frames**, after the expensive decode, so changing a focal never re-scores videos. One COLMAP camera per capture (per device + resolution group inside a photo folder). |
| 17 | Filters | **Measure → Array → Compare → Filter**: each criterion is a measure node that outputs an **Array** per element (reprojection error, view count, triangulation angle, distance to the camera area, k-NN distance, mirror-ghost share, votes, isolation, opacity, …); the math nodes turn Arrays into a true/false Selection; one generic **Filter** node per data type keeps the selected elements. Common recipes ship as node-group presets ("Reprojection error filter" = measure + Compare + Filter), so the one-node convenience stays (§7 Filters). |
| 18 | Node UI | Result-changing numbers are **parameter sockets** on the node: Blender's own Float / Integer / Boolean / Vector / Color sockets (subtype variants such as Factor, Percentage, Distance, Pixel for units and sliders), linkable like shader inputs; Blender's sockets carry no per-parameter range, so a parameter's min/max is checked when the node runs (an error on the node). Dropdowns for choices and checkboxes for switches are node properties. A group interface offers the Splatting link types and Blender's value types. **Performance tuning** (batch/chunk sizes, threads, prefetch, RAM cache, spill-to-disk limits) sits in a collapsible **Performance** section inside the node, with machine-wide defaults in the add-on preferences. Performance settings never change the result, so they are **not hashed**. |
| 19 | 4D | The scene is a static reference; new videos ("shots") are **localized against it** (scene poses fixed) and turned into **per-frame point clouds**, then **animated splats** over the frozen scene splats. Time is a property of handles, not a separate pipeline (§13). |
| 20 | Modules | Reusable **modules** = node groups: **Place media** (a new video or new photos, localized against the scene), **4D points**, **4D splats**, and the static stages too. A **Scene output** node bundles the finished scene into one **Scene** link, so a module needs one wire for the whole scene. Adding a new video = a Media node + module instances (§14). |
| 21 | Manual poses | An **Edit cameras** node can sit on any Cameras link: poses are edited as Blender cameras over the frame and the scene's points, stored as per-frame corrections in the .blend, and can be refined automatically from the manual start (§15). |
| 22 | Arrays | **Array** is a basic link type: one number (float, int or bool) per element of a **domain** (every decoded video frame, every written frame, every camera, every point, every splat), split into groups (one per capture, or one for all). The Array records its domain, so mixing Arrays of different data is an error, never a silent misalignment. Math nodes work on Arrays per element (§5 Arrays). |
| 23 | Joining | Consumers take **one** input of a data type; a **Join** node joins several (built: one Join with a Type for Frames, Cameras and Points; later pairs, masks, …), like Geometry Nodes' Join Geometry. One combined link then feeds every consumer (Features, pairs, Undistort, Training set) with one wire each. Multi-input sockets remain only on nodes that read several sources once (Frame Scores: several Media). |
| 24 | Names | Node, socket and setting names in **Title Case**, like Blender's own nodes ("Frame Scores", "Pick Frames", "Frames per Second"). Every socket and setting has a **tooltip** (socket `description`, property `description`); status messages stay sentence case. |

---

## 2. Architecture

```
Blender 5.3 (add-on, pure bpy, no heavy deps)          Worker Python env (preferences: path)
┌──────────────────────────────────────────┐          ┌─────────────────────────────────────┐
│ Node tree "Splatting" (custom NodeTree)  │  spawn   │ python -m splatting_worker <job.json>│
│ Bake manager: hashes, states, queue      │ ───────▶ │  torch, gsplat, pycolmap (CPU),     │
│ Timers: poll progress/log, load results  │ ◀─────── │  transformers, opencv, numpy, scipy │
│ Editors: objects, Mask data-blocks       │ progress │  calls the COLMAP binary / ffmpeg   │
│ Viewer: cameras, points, splats, rasters │  + files └─────────────────────────────────────┘
└──────────────────────────────────────────┘
```

- **Add-on** (`splatting_blender/`, Blender extension with `blender_manifest.toml`): node tree, node
  classes, sockets, panels, operators, bake manager, viewer. Uses only `bpy`, `mathutils`, `gpu`, `numpy`
  (bundled with Blender). No torch/pycolmap inside Blender: Blender's Python version is fixed per release
  and long Python calls freeze its UI.
- **Worker package** (`splatting_worker/`, a plain Python package installed into the worker env): one
  entry point per node type. Reads a job file (inputs' paths, settings, output folder), writes results +
  `result.json` + `log.txt` + `progress.json` into the output folder. Exit code = success/failure.
  The heavy logic ported from the notebooks lives here.
- **Add-on preferences**: COLMAP binary, worker Python executable, ffmpeg/ffprobe (default: on PATH),
  data root (scenes; C: is nearly full on this machine, so it must be selectable), vocab tree file/URL.
  A **Check setup** button: runs `colmap -h` (version), imports pycolmap/torch/gsplat in the worker env,
  checks CUDA, and warns when the binary's and pycolmap's COLMAP versions differ.
- **Blender threading**: `bpy` isn't thread-safe. Workers are subprocesses; the add-on polls them with
  `bpy.app.timers` (progress, log tail, completion) and touches `bpy` only from the timer.
- **Cancel**: kill the worker process. Steps that can resume (PatchMatch skips finished maps, training
  checkpoints) say so in the node UI.

### Worker environment (Windows is the risky part)
- torch (CUDA build), `transformers`, `opencv-python-headless`, `numpy`, `scipy`, `trimesh`, `pycolmap` (CPU
  wheel), `gsplat`.
- **gsplat on Windows**: prebuilt wheels exist only for some torch/CUDA pairs (index at
  `https://docs.gsplat.studio/whl`; reportedly torch 2.4 + CUDA 12.4 for 1.5.3). Otherwise it compiles its CUDA
  kernels on first use, which needs Visual Studio Build Tools (`cl.exe` on PATH, e.g. via `vcvarsall.bat`) and the
  CUDA toolkit. On Linux: `python3.x-dev`, ninja on PATH, `CUDA_HOME`, `TORCH_CUDA_ARCH_LIST` (see `CLAUDE.md`).
  Test this before building M6. Ask the user before installing anything.

---

## 3. Bake system

- **Handle**: every link carries a small JSON handle, never the data: `{type, path(s), hash, space, …}`.
- **Hash** (Merkle style): `hash(node type, node version, settings that change the result, input handles' hashes)`.
  Each **output** has its own hash, by default `hash(node hash, output name)`. A node whose outputs depend on
  different parts of its settings hashes each output from its own part only (Media: Videos from the video files,
  Photos from the photo files), so adding a photo doesn't re-score the videos. A linked **Array** counts by its
  hash like any input.
  Settings applied after the fact ("instant" settings: thresholds, display) are *not* hashed, and neither
  are **performance settings** (§8): a different batch size or spill limit must give the same result, so
  it must not invalidate a bake. A setting that does change the result (stride, image size, every N-th
  frame, max features) is a normal parameter even if it is mostly about speed.
- **Node kinds**
  - *Baked*: runs a worker, writes `bakes/<node type>/<hash>/`. States: **missing / stale / queued /
    running (progress) / baked / failed**. Shown as node colour + status line. A baked node may decide its
    work in Blender (`job_plan`, handed to the worker in `job.json`) and show it live before baking
    (`preview`): Pick Frames picks in Blender, shows "N of M frames" while stale, and its bake only writes.
  - *Lazy*: no worker, no folder; computes its output handle instantly (e.g. Filter cameras, Align,
    Apply masks, Combine masks). Still contributes to downstream hashes.
  - *Light*: cheap computation cached in a small file (kept-index lists of point filters, etc.); preview
    updates live while sliders move.
- **Bake** = bake missing/stale upstream nodes first, then this one (like `make`). **Free bake** deletes the
  folder. **Orphaned bakes** panel on the tree: hash folders no node in the .blend references, with sizes and
  delete (replaces the notebooks' `00_cleanup`). The node tree itself is the lineage graph.
- **Queue**: one GPU job at a time; CPU jobs alongside. Every job declares `gpu: true/false`.
- **Records**: `result.json` per bake (settings, input hashes, outputs, timings, versions) and an
  append-only `history.jsonl` per scene.

---

## 4. Data layout (new, no compatibility needed)

```
<data root>/<scene>/
├── <scene>.blend                 node tree, objects, Mask data-blocks
├── history.jsonl                 every bake (who, what, inputs, duration, result)
└── bakes/<node type>/<hash>/     one folder per baked node output
    ├── result.json  log.txt  progress.json
    └── … outputs (images/, masks/, depth/, database.db, model/, points.ply, splats.ply, ckpt.pt, …)
```
- Media can stay anywhere (paths in the Media nodes). Use paths without `:` in file names (Windows).
- Frames as JPEG; masks as 8-bit PNG (0 = ignore, COLMAP convention: COLMAP's mask files are
  `<image name>.png`); depth maps: COLMAP's own `.bin` where COLMAP produces/consumes them (PatchMatch,
  fusion), otherwise one format chosen once (suggestion: float16 single-channel EXR so the Image Editor can
  show them; OpenCV needs `OPENCV_IO_ENABLE_OPENEXR=1`), 0 = no data. **Decided**: float16 `.npy` per frame
  (`depth/<capture>/<frame stem>.npy`): the worker's OpenCV 5.1 wheel is built without OpenEXR; the Viewer colours
  them itself.
- Large intermediates (fusion spill buckets) live inside the bake folder and are deleted at the end.

---

## 5. Link types

| Link | Contents | Notes |
|---|---|---|
| Media | one or more videos; ffprobe info (size, fps, duration, rotation, HDR, container tags) | Media's Videos output |
| Video Frames | every decoded frame of one or more videos: capture, index, time; no pixels | Frame Scores. The domain of its Arrays (Sharpness) |
| Array | one number per element of a domain, per group; float / int / bool (§5 Arrays) | Sharpness, measures, math nodes. Drawn as a diamond socket |
| Frames | per-frame images (files) per capture + **space** (§6); optional EXIF and intrinsics per capture | Pick Frames (its bake writes them), Media's Photos, Join; Detect EXIF and Attach Intrinsics add to it |
| Database | COLMAP database (features ± matches) | Match makes a copy |
| Pairs | list of image pairs | from pair nodes, mergeable |
| Cameras | intrinsics, poses, frame names, **coordinate frame** (root model id + similarity transform), optional subset | |
| Views (built) | frames + cameras that match them pixel for pixel (undistorted pinhole model and its image files, one bake): Undistort makes them, Resize Frames resizes frames and intrinsics together; Train Splats reads them. Replaces the planned Training set link; masks and the held-out split will ride on it | |
| Points | xyz, colour, optional normals, optional **visibility** (which cameras saw each point: SfM tracks or fusion `.vis`), coordinate frame | |
| Markers | ArUco detections per frame (2D corners) | |
| Planes | mirror rectangles (centre, axes, size, reflecting side) | from Blender plane objects |
| Shapes | cut-out boxes / ellipsoids / cylinders | from Blender objects |
| Depth maps | per-frame depth (± normals) + space | 0 = no data |
| Masks | per-frame regions + space | resampled to the consumer's size. A mask is just a region; the consuming node says what it does with it (Apply masks: ignore; Per-frame points: keep only) |
| Neighbours | per frame: most covisible frames | from Covisibility |
| Training set | frames + cameras + masks + held-out split | |
| Splats | Gaussian parameters (PLY / checkpoint) + coordinate frame | |
| Volume (built) | voxels on a regular grid: one row per active voxel (`ijk`, view count, colour, mean position) + voxel size + coordinate frame | Fuse Depth. Blender's own name and format: the Viewer shows a Volume object reading `volume.vdb` (grids `density`, `views`, `color`), written by Blender's bundled `openvdb` module (the worker venv has no OpenVDB build) |
| Mesh (built) | polygon mesh (`mesh.npz`: vertices, faces, `Col` per vertex) + coordinate frame | the Geometry Nodes node's Mesh output (e.g. Grid to Mesh of a Volume); the Viewer shows it, Add to Scene makes an editable object |
| Scene | bundle of a finished scene: matched Database, aligned Cameras (with intrinsics per device), filtered sparse Points, cleaned dense Points, final Splats, Planes, Shapes, coordinate frame | from Scene output; modules unpack what they need |

### Arrays

An Array is the plugin's equivalent of a Geometry Nodes field evaluated on a domain: values without the data
they describe, tied to it by the domain's identity.

- **Handle**: `{type: "array", domain: <hash of the defining handle>, dtype, groups: [{id, n, file, key}]}`. The
  values sit in `.npz` files in the bake folder of the node that measured them (no JSON lists of millions of
  numbers). Arrays computed in Blender (math nodes) live in memory and are written into the consuming job's own
  folder (`<bake>/inputs/`) when a worker needs them.
- **Domain**: the hash of the handle whose elements the values belong to (Frame Scores' Video Frames, a Points
  handle, a Cameras handle). A node that changes the element set (a filter, Pick Frames, a merge) starts a new
  domain; Arrays measured on the old one no longer fit and say so on the node.
- **Groups**: one per capture for frame and camera domains, one (`all`) for points and splats, so per-video
  arrays stay per video ("arrays of arrays") and a sharpness median per video makes sense.
- **Math nodes** (Math, Compare, Clamp, Map Range, Boolean Math, Switch, Float to Integer) work per element when
  an Array is linked: numbers broadcast, two Arrays must share domain and group sizes, the result is an Array on
  the same domain. Their sockets are drawn as diamond-with-dot (number or Array), Array sockets as diamonds,
  as Geometry Nodes draws fields. A single-number setting (Pick Frames' fps) refuses an Array with an error on
  the node.
- **Fields**: Random Value with no data linked outputs a field (`{type: "field"}`, in memory: a function of the
  data). Math nodes given a field output a field, and the field becomes an Array on the data of the node it
  reaches: a Selection or Held Out (the data it filters), Set Point Colour's Colour (its Points). A field linked
  where no data goes with it (Rolling Statistic, the Viewer) is an error on that node. A field's hash on its data
  = hash(field, data), so a bake fed by one stays valid while the data does.
- **Consumers**: Pick Frames (Selection), Filter nodes (Selection = a bool Array), the Viewer (summary per group and
  a plot; several Arrays stack as panels of one plot, a vector Array as one panel per component; Points coloured by an Array: Set Point Colour, or the Viewer's Colour by Array).
- **Vector Arrays** (dtype `vector`, n × 3: positions, directions, colours as r, g, b) and a **Vector** value socket (one vector; numbers convert into it as x = y = z, never back). **Combine XYZ**, **Separate XYZ** and **Vector Math** (Blender's operations; a Vector and a Value output, one shown per operation) work on single vectors or per element, numbers and number Arrays broadcasting to all three components. The number math nodes refuse vectors with an error.
- **Measures**: nodes that compute an expensive per-element number output it as an Array (Frame Scores:
  Sharpness; Distance to Cameras: Outside Cameras; Multi-view votes: Agree and
  See-past; Isolation; …). Cheap per-element measures can be Array outputs of the data node itself (Splats:
  opacity, scale).
- **Point attributes** (as Geometry Nodes attributes): per-point values a producer already knows travel in the
  Points file and are listed in the handle (`attributes`, key: dtype); the mappers store reprojection error, view
  count, triangulation angle (and the tracks, `track`). **Point Attributes** (Li) reads them from any Points as
  Arrays, instantly, filtered Points included (their kept points' values), so no measure node reopens the
  COLMAP model. Later producers add theirs (fusion: view count from `.vis`; Join of Points: Source).
- **Rolling Statistic**: median / mean / minimum / maximum over a window of neighbouring elements, per group
  (per video for frame Arrays). It is what the blur test needs: Sharpness ≥ blur ratio × Rolling Median of
  Sharpness, so the test is three nodes instead of settings hidden inside Pick Frames.
- **Array Statistic** (as Geometry Nodes' Attribute Statistic): Mean, Median, Sum, Min, Max, Range, Standard
  Deviation, Variance and a Percentile (slider) of an Array; Data Type Float or Vector (per component, the other
  set of outputs hidden). Single numbers over the whole Array, or **Per Group**: each element gets its group's
  statistic as an Array on the same data, so per-element math works (Sharpness ÷ its video's Max).
- **Float Curve** (as the shader Float Curve): a number or every element of an Array through a curve drawn with
  Blender's own curve editor, with Factor. A Python node can't own a CurveMapping, so each node keeps a hidden
  shader node tree (`.Splatting Curve`, one Float Curve node) behind a pointer property (saved, copied and
  appended with the node, removed with it) and draws its widget. Curve edits give no update callback: the timer
  compares the points every tick (0.25 s while a Float Curve exists). Evaluated from a 1025-sample table with
  numpy; the curve's points and Extend mode are in the hash.
- Later, if needed: **Sample by time** (an Array on one video's frames
  read at another domain's times), a **Time** Array output on Frame Scores (then Start/End become Compare
  nodes too).

**Time.** Every per-frame item carries a **timestamp**: capture start (container `creation_time`, or a Sync
offset, §13) + frame time. Frames, Cameras, Depth maps and Masks are per-frame already. Points and Splats can be
**static** (one set, the scene) or **timed** (one set per frame, or one set with motion over time); the handle
says which, the Viewer plays timed handles on Blender's timeline, and nodes that only accept static input say
so. Static scene captures keep timestamps too, but are treated as one instant.

**Coordinate frames.** Every geometric handle records its frame (`coords`: root model, 4 × 4 similarity from the files' coordinates, aligned flag; `core/coords.py`). Align and Scale change only that matrix, never the files; nodes computing on the files convert their results (Distance to Cameras multiplies by the scale). Planes and Shapes are stored in the root
model's frame, so re-aligning keeps them in place (the notebooks did this by hand for mirrors). Nodes
convert automatically; mixing handles from different root models is an error.

**Consistency checks.** Nodes that need Cameras + Points together (registration, filters using tracks,
covisibility) check that the points' visibility refers to the connected cameras (same root model, or a
subset/transform of it) and show an error otherwise.

---

## 6. Raster spaces, masks and undistortion

Frames, Depth maps and Masks are all "one image per frame". Each such handle records its **space**: the
Cameras it belongs to (raw with distortion, or undistorted pinhole) and the size.

- **Mask sources** (all output Masks):
  - **Manual masks**: Blender's built-in **Mask** data-blocks (Movie Clip Editor / Image Editor Mask mode:
    spline shapes, feather, keyframed with interpolation between keys, can be parented to tracked points or
    plane tracks so they follow moving objects). One Mask per capture, drawn over that capture's frames
    loaded as an image sequence. Bake = rasterise every frame (compositor Mask node or own rasteriser of the
    splines; decide in M4). Default: drawn on undistorted frames.
  - **Masks folder**: imports masks made elsewhere (matched by frame name); the user picks the Frames they
    belong to (sets the space).
  - **Mirror masks**: Cameras + Planes + Points (occlusion test) → rendered directly in the cameras' space
    (raw or undistorted). Ref: `mirror_mask`, `clip_near`, `orient_mirror` (01).
  - **Shape masks**: Cameras + Shapes → silhouettes. Ref: `cutout_mesh`, `cutout_mask` (02).
- **Combine masks** (lazy): union (default) / intersect / invert.
- **Apply masks** (lazy): Frames or Depth maps + any number of Masks (ignore where any mask covers).
  Masks must be in the same space (size may differ: resampled nearest). A different space is an error that
  says "route through Undistort". Default = **attach** (no copy); consumers honour attached masks:
  - Features → COLMAP feature extraction `mask_path` (features skip masked areas, e.g. people in SfM).
  - COLMAP fusion → `StereoFusionOptions.mask_path` (verified in the notebooks: masks are rescaled to the depth
    maps, missing files are fine).
  - Prompt depth / voxel fusion → masked pixels = no data.
  - Train → masked render pixels replaced by the photo's (no loss, no gradient there). Ref: `apply_mask` (03).
  Option **write** (depth maps only): masked depth set to 0 on disk. Never burn masks into frames as black.
- **Undistort** (baked; built for Frames + Cameras → Views): Cameras (with distortion) + any number of
  Frames / Depth maps / Masks in that raw space → undistorted pinhole Cameras + the undistorted version of each
  input. The model's cameras are rescaled to the linked frames' size first (`Camera.rescale`), so Resize Frames
  before Undistort sets the training size; model frames are matched to linked frames by capture and file name
  without extension. Output: `sparse/*.bin` (COLMAP's MVS layout), `images/<capture>/…`. All inputs share one
  undistorted camera (`pycolmap.undistort_camera` with the node's options), so they line up exactly.
  - Frames: COLMAP's `image_undistorter` (binary).
  - Masks and depth maps: per-pixel remap built from the two COLMAP cameras: undistorted pixel →
    `Camera.cam_from_img` → ray → raw camera's `img_from_cam` → source pixel; OpenCV `remap` with
    **nearest** sampling (bilinear would grey mask edges and invent depths at object edges). Masks may
    optionally use bilinear + threshold for smoother edges. Depth values are unchanged (same rays, only
    pixel positions move). This remap is the one custom piece; small, built on pycolmap functions.
  - Verified in pycolmap 4.2.1: `undistort_camera`, `undistort_image`, `undistort_images`,
    `Camera.cam_from_img`, `Camera.img_from_cam`, `ImageReaderOptions.mask_path` / `camera_mask_path`.
- Optional later: draw manual masks on the **original video** in the Movie Clip Editor (smooth 60 fps) and
  sample them at the extracted frames' times (Pick Frames records each frame's source index).

---

## 7. Node catalogue

Kinds: **B** baked (worker), **L** lazy, **Li** light (cached small file, live preview), **O** takes Blender
objects/data-blocks. "Ref" = function(s) in the notebooks to port.

### Input & frames
| Node | Kind | In → Out | Notes / ref |
|---|---|---|---|
| Media | Li | file or directory → **Videos** (Media) + **Photos** (Frames) | one node per input: a video file, a photo, or a folder (file picker / folder picker). ffprobe info cached; shows resolution, fps, duration, rotation, HDR warning. Each output hashes only its own files. Ref: `probe_video` (01) |
| Frame Scores | B | Videos (any number of Media) → **Video Frames** + **Sharpness** (Array) | decode each video once: every frame's time, and its sharpness (variance of the Laplacian on a half-size grey copy) as an Array on Video Frames; no pixels kept; a sharpness plot per video. Ref: `score_frames` |
| Pick Frames | B | Video Frames + Selection (bool Array, optional) → Frames (raw) | one frame per 1/N s (slider, default 5 fps) among the selected frames. **Per Interval**: any selected frame within each interval, the one nearest its middle (static scenes: a blurry frame is replaced by a sharp neighbour); **Even Steps**: only the frame at each step, steps whose frame isn't selected are left out (4D shots). The blur test is the Selection, built from nodes: Sharpness ≥ blur ratio (0.6) × **Rolling Median** (31 frames) of Sharpness (Rolling Statistic → Math Multiply → Compare). The pick runs in Blender, so the node shows "N of M frames" live while stale; **Bake** decodes the video once more and writes only those frames (the worker gets the picked indices as its job plan, §3). **Format**: JPEG (quality slider) or lossless PNG, see Frame files below. Ref: `sample_frames`, `write_frames` |
| Join (Frames) | L | Frames (any number) → Frames | joins Pick Frames outputs and Media photos (and other Combines); each capture stays its own capture and camera; duplicate capture ids or mixed spaces are errors |
| Transform Frames | B | Frames → Frames | crop (share of each side), flip X/Y, rotate in quarter turns, scale (≤ 1), in that order; writes the frames (JPEG or PNG, same names with the format's extension) per capture, sizes shown before baking. A start focal the frames carry (EXIF, attached intrinsics) follows the new geometry, and photos keep their EXIF in the written files (Pillow): Orientation 1, the new size, no thumbnail, the focal exact as FocalLength + focal-plane resolution and rounded as the 35 mm equivalent, so Detect EXIF works before or after it. Pixels as stored: the EXIF orientation tag is ignored, as COLMAP does (the worker's `read_image`). Raw frames only, and before anything that measures them (intrinsics, features). No arbitrary angles: the black corners would give SIFT false edges. Downscaling for COLMAP alone isn't needed (Features' max image size) |
| Resize Frames | B | Frames → Frames | one size for every frame (photos are often far larger than video frames). **Long Side** (px, aspect kept) or **Size** W × H: **Crop to Fill** scales to cover and cuts the overflow evenly (exactly W × H), off fits inside; **Match Orientation** swaps W and H for frames of the other orientation (a landscape photo isn't cut to a portrait strip); **Do Not Enlarge** caps the scale at 1. Never stretches: pixels stay square, so one focal per capture and the start-focal priors hold. Same Format, EXIF and focal handling as Transform Frames (shared worker loop, `rewrite_frames`); sizes shown before baking |
| Detect EXIF | B | Frames → Frames (+ EXIF) | optional, a small CPU bake (Pillow in the worker; Blender has no EXIF reader). Reads make, model, focal length (mm and 35 mm equivalent), stored size; splits a photo capture by device + size (one camera each). Video frames aren't opened (frames decoded from video have no EXIF); they get the container's make/model. The focal comes from FocalLength × focal-plane resolution when a file has both (exact), else from the 35 mm equivalent. Ref: `read_exif`, `equiv_35mm` |
| Attach Intrinsics | L | Frames → Frames (+ intrinsics) | every capture of its input (one node per chain, joined by Join): focal **From EXIF** (needs Detect EXIF upstream, error otherwise; captures without an EXIF focal, i.e. video, use the slider) or **Static**: camera model (dropdown), focal as factor × long side (slider; a phone's main camera ≈ 0.67, ≈ 0.73 stabilised) or fx/fy, principal point = centre of the actual frame by default; "lock intrinsics" checkbox. Shows the 35 mm equivalent. Without this node COLMAP's own default applies (1.2 × long side) |

Typical chain:
```
Media ─Videos→ Frame Scores ─Video Frames──────────────────────────────────────────→ Pick Frames ─┐
                            └─Sharpness─┬→ Rolling Median → × blur ratio ─→ Compare ≥ → (Selection)  ├→ Join ────────→ Attach Intrinsics → Features, …
                                        └───────────────────────────────────↗                       │
      ─Photos───────────────────────────────────────────────────────────────────────────────────────┘
```
**Frame files.** Nodes that write frames (Pick Frames, Transform Frames, Resize Frames, later Undistort) have a **Format**: JPEG
(default, quality slider) or **PNG** (lossless, ≈ 5× the size), so frames written by several nodes in a row don't
stack compression errors. No WebP: COLMAP 4.2.1 can't read it. The format enters the hash only when it isn't JPEG.

Every link may carry **several captures**; each keeps its own intrinsics and becomes its own COLMAP camera.
Use separate chains when captures need different settings (e.g. a different fps), and join them with Join.

### Sparse reconstruction (COLMAP binary)
| Node | Kind | In → Out | Notes |
|---|---|---|---|
| Features | B | Frames (one link; Join joins captures) (+ Masks) → Database | `feature_extractor`, **one call per capture** with `single_camera`, so each capture is exactly one camera with its own start intrinsics (Attach Intrinsics; reader options are per call). Image names `<capture id>/<frame>`: COLMAP reads one image root, which Features builds in its bake as directory junctions (Windows) / symlinks to each capture's frame folder, nothing copied; Match and the mappers use that root. Sliders: max image size (3200), max features (8192); DSP-SIFT checkbox (CPU only, on by default as in the notebooks). Fresh DB per hash |
| Sequential pairs | Li | Frames → Pairs | within a capture; overlap must span ≥ 3 s of footage (warn) |
| Vocab-tree pairs | B | Database → Pairs | loop detection / links between captures; COLMAP's vocab tree (auto-download URI). pycolmap 4.2.1 has `VocabTreePairGenerator` |
| Exhaustive pairs | L | Frames (subset) → Pairs | e.g. only around a gap |
| Spatial pairs | Li | Database/Cameras → Pairs | needs priors/poses |
| Merge pairs | L | Pairs… → Pairs | union |
| Match | B | Database (+ Pairs, later) → Database (copy) | COLMAP's own matchers: **Sequential** (overlap 20, quadratic, loop detection with the preferences' vocab tree URI, auto-downloaded; default), **Exhaustive**, **Vocab Tree** (N most similar frames); guided matching. A linked Pairs input (pair nodes, `matches_importer`) comes with the 4D "against scene" use. Info: verified pairs, frames matching nothing, weak links; plot: match matrix + link curve. Ref: `match_matrix` |
| Global mapper | B | Database → Cameras + Points | default (> 1000 images: always; see §9). Refine focal / distortion, max tracks |
| Incremental mapper | B | Database → Cameras + Points | `ba_global_function_tolerance = 1e-6`; refine focal / distortion, initial pair angle, accept harder frames |
| Model stats | Li | Cameras + Points → (panel + PNG) | registered frames, split models, fx vs prior, reprojection error, track length, far-away cameras. Ref: `model_stats` |

### Model editing (each a small COLMAP building block)
| Node | Kind | In → Out | Notes |
|---|---|---|---|
| Filter Cameras | Li | Cameras (+ Selection) → Cameras | instant subset: Selection (e.g. Pick Cameras, or Index → Math Modulo N → Compare = 0 for every N-th frame per capture; Boolean Math Not inverts; Capture Selection = the captures ticked in its dropdown, And-ed in). Output = the same Cameras with a kept-frame mask (`keep`, like Filter Points; chains); the Viewer, Find Lost / Pick Cameras, Distance to Cameras read only kept frames (`camera_arrays`, `scene3d.load_npz`); baked nodes (Register Images, Triangulate, Bundle Adjust, Detect Markers) deregister the others first (`keep_selected_frames`). Replaces "captures" in training and the PatchMatch subset |
| Find Lost Cameras | Li | Cameras (+ Points with tracks) → Jump + Points Seen (Arrays on the Cameras, one group per capture) | Jump = share of the scene size (largest side of the 1st–99th percentile camera box, §9): video frames from the median centre of ±N neighbouring frames (Neighbours, default 10), photos outside the box. Points Seen = observations in the points' tracks (filtered Points: kept points only). Jump alone also rises where the walk speeds up or turns (sample scene: 80 of 1295 frames > 0.1, most seeing thousands of points), so a lost-frame Selection combines both: Jump > 0.1 and Points Seen < 200 → Register images. Ref: lost-cams cell in 01 §6c |
| Pick Cameras | Li | Cameras → Selection (bool Array on the Cameras) | frames picked by hand: typed numbers/ranges ("12, 40-55", the Viewer's Item numbers); **Selected Frustums** adds the frustums with a selected vertex in a Viewer's frustum mesh (Edit Mode), **Shown Frame** the frame Look Through Camera shows (both matched by the Cameras file, so they work through Align / Scale). Into Register Images' Selection |
| Register Images | B | Database + Cameras (+ Points) (+ Selection: bool Array on the Cameras) → Cameras + Points | drops the selected frames (**Only Remove**: and stops there, no Database needed), then registers them and every database frame no model has, one by one with pycolmap's `IncrementalMapper` (PnP, triangulate, local BA; `fix_existing_frames`, intrinsics fixed), repeating rounds while frames come back. COLMAP's `image_registrator` can't drop frames and does no local refinement. Points through Filter Points: the removed points are deleted from the model first. No global retriangulation/BA (19 GB on 7000 frames). The kept poses don't move (smoke test: ≤ 1e-16), so `coords` pass through. Ref: 01 §6c |
| Triangulate | B | Database + Cameras (+ Points) → Cameras + Points | poses fixed (pycolmap `triangulate_points` = COLMAP's `point_triangulator`, on a copy of the database). **Clear Points** (default, COLMAP's) starts from none; off extends the existing tracks (Points through Filter Points: removed ones deleted first). **Refine Intrinsics** off by default. Smoke model: 103 k → 130 k points, 1.15 → 0.97 px, 20 s. Also after pose-refined training |
| Edit cameras | L, O | Cameras (+ Points, Frames) → Cameras | manual pose corrections over the frame, per-frame refine; see §15 |
| Bundle Adjust | B | Cameras (+ Points) → Cameras + Points | switches: Refine Poses / Focal Length / Principal Point (off) / Distortion, Loss (squared, Soft L1, Cauchy), Max Iterations. Gauge fixed by two frames (`TWO_CAMS_FROM_WORLD`), so Align / Scale still fit. CPU only (§9); Ceres' direct sparse solver kept above 1000 images (`ceres.max_num_images_direct_sparse_cpu_solver`): sample scene, 1296 frames, 529 k points: 58 s vs 250 s with the default iterative solver, same result |
| Detect Markers | B | Cameras → Markers | ArUco (`DICT_6X6_250` default, dropdown) in every registered frame (threads; frames from the Features image root), each corner triangulated with `pycolmap.estimate_triangulation` (≥ 3 views, 2°, 3 px): `markers.npz` = ids, corners m × 4 × 3 (files' coordinates), views, every detection. Info lists triangulated ids and those seen but not triangulated. The Viewer draws red corner brackets per marker and a red "#id" in its plane, in front of the printed face. Ref: `detect_aruco`, `triangulate_corners`, `detect_markers` |
| Align | Li, O | any of Cameras, Points, Markers → the same (each an optional pass-through pair, `GEOMETRY` in `nodes/cameras.py`) | changes only `coords.matrix` (files untouched, Arrays still fit via `aliases`). **Empty**: an Empty object's location + rotation become origin and axes (z = up), in the Viewer's display space (new = inverse(Empty) · display); **Place Empty** puts one at `auto_upright` (phones held upright, floor = 2nd percentile); moving it re-aligns live (depsgraph handler). **Markers**: ids typed ("3, 7", empty = all): 1 = its own axes, several = plane through them (`tag_frame`). Keeps an earlier Scale. Ref: `auto_upright`, `tag_frame` |
| Scale | Li | any of Cameras, Points, Markers → the same (like Align) | changes only `coords.matrix`, about the origin. **Markers**: mean measured side (chosen ids) = Marker Size (a scene length, default 70 mm; saved nodes' old millimetre value is converted on load); info: sides and spread in scene units. **Factor**: a number. Distance to Cameras reports in the scaled units. Ref: `marker_sides` |
| *Measures + Filter* | Li / B | Points (+ …) → Array(s); Points + Selection → Points | measure nodes output Arrays; Compare / Boolean Math build the Selection instantly; Filter keeps it (its output holds only the kept points; to see the removed ones, Boolean Math Not → a second Filter → Set Point Colour into the same Viewer); info line "kept N of M". See Filters below |
| Mirrors | L, O | plane collection + Cameras + Points → Planes | **Snap to wall** button (SVD fit to points around the edge, ref `snap_mirror`); normal turned to the reflecting side from the cameras (`orient_mirror`) |
| Shapes | L, O | collection of boxes / ellipsoids / cylinders → Shapes | |
| Crop points (built as the Geometry Nodes presets Keep / Remove Inside Mesh: Points, Splats or Volume + a collection of meshes) | Li | Points + Shapes → Points | removes points inside. Ref: `inside_cutouts` |

### Measures and filters (decision 17)
A criterion = a **measure** node (outputs Arrays on the data's domain) + math nodes (a bool Selection) + one
generic **Filter** node per data type. Expensive measures are baked and cached per input hash; Compare and
Filter run instantly, so sliders preview live. Each recipe ships as a node-group preset with the familiar name.

| Measure | Works on → Arrays | Typical selection | Ref |
|---|---|---|---|
| Point Attributes (Li) | Points → Reprojection error (px), View count, Triangulation angle (°): the values stored with the Points (the mappers store all three) | error ≤ 2, views ≥ 3, angle ≥ 2 | `point_metrics` (computed once by the mapper's export) |
| Distance to Cameras (Li) | Points (any) + Cameras → Outside cameras: distance outside the 1st–99th percentile box of the camera centres, never min/max | ≤ margin | prune "crop" in 01 |
| k-NN distance | Points or Splats → mean distance to k neighbours | ≤ mean + std ratio × std (Array Statistic) | `knn_mean_distance` |
| Mirror ghosts | Points with visibility + Cameras + Planes → share of observers seeing it through a mirror | ≤ share | `through_mirror`, `mirror_ghosts` |
| Multi-view votes | Points + Depth maps + Cameras → Agree (count), See past (share) | agree ≥ N and see-past ≤ X % | `multiview_votes` |
| Inside shapes | Points or Splats + Shapes → inside (bool) | not inside | `inside_cutouts` |
| Isolation | Splats → isolation score (k = 10/20/30) | ≤ std ratio (2.0) | `isolation_scores` |
| Splat attributes | Splats → Opacity, Scale | opacity ≥ 0.05 | 03 §6 |
| Find Lost Cameras | Cameras (+ Points) → Jump, Points Seen | lost: jump > 0.1 and points seen < 200 | 01 §6c |
| Frame Scores | Videos → Sharpness | Sharpness ≥ 0.6 × Rolling Median (31) → Pick Frames' Selection | `sample_frames` |

| Filter | In → Out | Notes |
|---|---|---|
| Filter Points (Li) | Points + Selection (bool Array on those Points) → Points | the same points file plus a kept-point mask (`keep`, a bool Array over the unfiltered points; `source` = their hash), so it is instant and chains; workers get the mask as a file in the job folder. Measures on filtered Points (Point Attributes, Distance to Cameras) honour the mask. The Viewer shows only the kept points, with Arrays measured on the Points (or on their `source`) as attributes, optionally colouring them (blue → yellow over the 1st–99th percentile); new domain |
| Set Point Colour (Li) | Points + Colour (a colour, or a vector Array of r, g, b per point, or a number Array = grey) → Points | the Viewer's colours (`colour` in the handle: a list, or a vector Array over the points file so later filters keep each point's colour; Colour by Array wins). The same points: Arrays and Selections measured on the input still fit (`aliases`) |
| Filter Splats | Splats + Selection → Splats | |
| Filter Cameras | Cameras + Selection → Cameras | see Model editing |
| Capture Selection (built) | Data (Cameras, Views, Frames or Video Frames) → Selection | the captures ticked in a dropdown of the linked data's captures (multiple-choice dropdown, `nodes/choices.py`: the picks stay comma-separated text; Align/Scale pick markers the same way) |
| Index (built) | Data (Points, Cameras, Views, Frames or Video Frames) → Index, Capture Index | generic per-element counter; with Math Modulo and Compare it gives every N-th selections (Filter Cameras, Train Splats' Held Out) |

### Rasters & masks (§6)
Undistort (B) · Manual masks (B, O) · Masks folder (L) · Mirror masks (B) · Shape masks (B) · Combine masks (L) · Apply masks (L).

### Dense geometry
| Node | Kind | In → Out | Notes |
|---|---|---|---|
| Covisibility | B | Cameras + Points (visibility) → Neighbours | frames sharing the most points. Ref: `covisibility` (≈ 23 s for 7054 frames) |
| PatchMatch (built: Views → Depth Maps, COLMAP binary since the worker's pycolmap has no CUDA; the geometric `.bin` maps and normals stay in the bake for COLMAP fusion, the frame copies are removed) | B | Frames (undist.) + Cameras (subset) + Points → Depth maps (+ normals) | `patch_match_stereo`. Workspace built from the subset model (MVS reads `<ws>/sparse/*.bin`, aborts on missing files or a frame with no sources). Rerun skips finished maps. Ref: `make_mvs_workspace`, `mvs_frame_names` |
| COLMAP fusion | B | Depth maps (+ attached masks) + Cameras → Points (with `.vis` visibility) | `stereo_fusion`, geometric. Ref: `fusion_visibility` |
| Render points (built: Render Points; Seen Points Only = SfM tracks instead of Neighbours, Point Size = footprint) | B | Points (+ Neighbours: keep points the N most covisible frames measured, default 20) + Cameras → Depth maps | z-buffer, each point covers its voxel footprint, cells > 10 % behind their 3×3 neighbours dropped. Ref: `cloud_depth`, `average_down` |
| Monocular depth (built, on Views) | B | Frames → Depth maps (relative) | Depth Anything V2 (transformers). Only a hole filler. Ref: `predict_disparity` |
| Fill depth (built) | B | Depth maps (measured) + Depth maps (monocular) → Depth maps | per-frame fit of the monocular map to the measured one, fill holes. Ref: `fit_inverse_depth`, `aligned_depth`, `depth_prompt` |
| Prompt Depth Anything (built: Prompt Depth) | B | Frames + Depth maps (hole-free prompt) → Depth maps | every frame or every N-th. Ref: `predict_prompted_depth` |
| Merge depth | L | Depth maps… → Depth maps | priority order (e.g. own PatchMatch map first, then rendered points) |
| Voxel fusion (built: Fuse Depth) | B | Depth maps (+ masks) + Cameras → Volume | stride, voxel size, min views; spills to 32 bucket files (§9); the kept voxels with colour, view count and mean position (Volume to Points makes Points of them). Ref: `backproject`, `voxel_key`, `per_frame_voxels`, `spill_voxels`, `fuse_bucket` |
| Volume to Points (built) | L | Volume → Points, Voxel Size | Geometry Nodes' Grid to Points: one point per active voxel; Voxel Size = the grid spacing in scene units (Points carry no voxel size) |
| Volume Attributes (built) | L | Volume → Array ×2 | View Count, Colour per voxel (as Point / Splat Attributes) |
| Filter Volume (built) | L | Volume + Selection → Volume | kept-voxel mask over the same file (as Filter Points); all Volume readers honour it |
| Volume Boolean (built) | B (in Blender) | Volume 1 + Volume 2 → Volume | Mesh Boolean's Intersect / Union / Difference: Intersect and Difference test Volume 1's voxel centres in Volume 2 (any grids); Union needs one grid (same voxel size and coordinates), overlaps keep the better-seen voxel |
| Sample Volume (built) | L | Points + Volume → Inside, View Count, Colour (Arrays on the Points) | Geometry Nodes' Sample Grid: the voxel each point falls into (Align / Scale followed); a volume as a mask without emulating it with points |
| Free-space grid | B | Depth maps + Views → Volume grid `free` | how often a frame's ray passes through each voxel (the multi-view check during fusion). GPU ray marching (torch) |
| Multi-view Votes (built) | B | Volume or Points + Depth maps + Views → Full, Empty, Empty Share (Arrays on the input) | full within Tolerance (5 %), empty past Free Margin (10 %) with the 3×3 nearest test; voxels vote at their mean position. GPU. Then Compare → Filter Volume / Filter Points (instant). Ref: `multiview_votes` |
| Join, Points type (built, baked: it writes one points file) | B | Points (any number) → Points + Source (int Array) | union; Source = which input each point came from. The same Join node joins Frames and Cameras (one model: the frames any input keeps) instantly |

### Splats
| Node | Kind | In → Out | Notes |
|---|---|---|---|
| Train Splats (first version, built) | B | Views + Points → Splats (`splats.ply`, `ckpt.pt`, `live_splats.ply` while training (Update Every, SH degree 0), `metrics.json`, `preview.jpg` = render \| held-out photo) | Steps, Max Gaussians (MCMC cap), SH degree, start size, anti-aliased; Held Out = an optional yes/no Array on the Views (Index → Modulo 8 → Compare = 0). Views trained at their own size (Resize Frames on the Views makes them smaller, cameras included). MCMC + SelectiveAdam, loss 0.8·L1 + 0.2·(1−SSIM) + MCMC regularisers, frames streamed 8 ahead. Sample scene, 1296 frames, 311 k SfM points, 7000 steps: 2.6 min, 1 M Gaussians, held-out 23.8 dB |
| Training set | L | Frames (undist., masks attached) + Cameras (+ held-out every N) → Training set | captures subset = Filter cameras upstream |
| Train gsplat | B | Training set + Points (init) **or** Splats (fine-tune) (+ Planes, mirror mode) → Splats + Cameras (refined if pose opt) + metrics | MCMC, SelectiveAdam, dense-init scale 1.0, streaming frame loader (§9). Live preview. Ref: `make_views`, `init_splats`, `make_trainer`, `train`, `render`, `evaluate`, `behind_mirrors`, `pose_correction`, `load_frame`, `read_splat_ply` |
| Splat Attributes, Neighbour Distance (B) → Filter Splats; inside meshes = Geometry Nodes preset | Li | Splats → Splats | chat §19 floater cleanup as measure + Compare + Filter (see Measures and filters); Neighbour Distance also measures Points |
| Export splats | B | Splats + axis convention (Y-down / Z-up / Y-up, yaw) + format → file | rotates positions, quaternions **and SH** (fit per export with `gsplat.spherical_harmonics`). Ref: `rotate_splats`, `orientation_matrix` |
| Environment from Splats (built) | B | Splats + an Empty (where an inserted object stands) → Environment (360° `environment.hdr`, Blender's equirectangular layout, Blender world axes) | Lighting for meshes placed in the splat scene: EEVEE's light probes don't capture Blender's Gaussian splats (checked: a chrome object reflects only the World), so gsplat renders a cube of six 90° views at the Empty (Gaussians nearer than Near Clip skipped), remapped to a panorama, sRGB → linear; Highlight Boost scales near-white pixels up (lamps and windows were clipped in the photos). **Use as World** puts it in the scene's World. Hash: the Empty's position (1 mm), not its rotation. Later: Lights from Splats (bright clusters → area lights) |

### Utility
- **Values and math**: Value, Integer, Boolean; Math, Clamp, Map Range, Compare, Boolean Math, Switch, Float to
  Integer, on numbers or per element on Arrays (§5 Arrays); Rolling Statistic on Arrays. A linked number hashes
  like the same typed number.
- **Viewer**: shows whatever is plugged in, any number of links; Arrays as a summary per group (count, min / median /
  max, or the share of true) plus a plot: matplotlib in the worker's Python, run in the background and cached per
  set of arrays, one panel per array and group stacked in link order (numbers as a line, true/false as a green/red
  strip); a single Array with the measuring worker's own plot shows that one. Cameras → frustums (sized from 1st–99th percentile of the camera
  spread; **Show Frustums** off hides them) and **Look Through Camera**: a Blender camera at the Item's frame with COLMAP's focal length and principal point (no distortion) and the original image as its background image, made the scene camera, viewports in camera view; Points → PointCloud object (Import PLY / geometry nodes); Splats → Blender 5.3's native splats (built: a PointCloud of type `GAUSSIAN_SPLAT`, attributes as its SPZ importer writes them, read from `splats.ply`; 2 M Gaussians in ≈ 3 s)
  (import from PLY; no export in 5.3); Frames / Depth maps / Masks → Image Editor with a frame slider.
- **Frame** and **Reroute** (Blender's own layout nodes, Add → Layout): the evaluation follows reroutes and ignores
  frames.
- **Mute** (M): a muted node passes the input of each output's type through (Blender's internal links), as in
  Geometry Nodes; a muted Viewer shows nothing.
- **Geometry Nodes** (built): runs a vanilla Geometry Nodes group on Points, Splats (a PointCloud, splat attributes
  included) or a Volume (a Volume object reading `volume.vdb`) inside Blender and bakes the result as the same type,
  a Mesh or Points; hash = the input plus a fingerprint of the group (nodes, interface defaults, the objects it
  reads with their placement and mesh vertices). A Volume comes back through a read-back modifier (Grid Voxelize →
  Grid to Points on `density`, `views` and `color` sampled there): voxels with density > 0.5 on the input's grid.
  The group's inputs are drawn on the node like a modifier panel. Presets: Keep / Remove Inside Mesh, for the node's
  Type (Meshes = a collection: Collection Info (Relative) → Realize Instances → Mesh to SDF Grid → Sample Grid < 0;
  overlapping meshes act as their union, checked against a ray-cast inside test that gets overlaps wrong). Volume:
  at its voxel size → Grid Deactivate Voxels. Points / Splats: Voxel Size input → Delete Geometry; Splats test their
  centre, Margin (in σ, the largest scale) shifts the threshold so keep drops splats sticking out and remove also drops
  splats reaching in (band widened to the largest reach, at most 32 voxels). Elements within about a fifth of a voxel
  of the mesh's edges may land either way and Volume to Mesh (Grid Dilate And Erode → Grid Mean →
  Grid to Mesh, Col from the nearest voxel) and Remove Small Blobs (Min Voxels, Gap: each voxel centre a ball of
  radius ((Gap + 1) × √3/2 + 0.1) voxels, Points to SDF Grid at half the voxel size (at the voxel size a one-voxel
  gap has no sample in it) → Grid to Mesh → Mesh Island; islands with negative signed volume are hollows inside a
  blob and are dropped, each voxel takes its nearest vertex's island, Accumulate Field counts voxels per island →
  Grid Deactivate Voxels below Min Voxels; Fuse Depth sample, 1.04 M voxels, Gap 1: 12 s, ≈ 5 GB, removes 7369
  voxels, all from blobs under 20 voxels by exact labelling). This replaces dedicated Inside Mesh / Volume to Mesh /
  Mesh to Volume / blob filter nodes. Anything vanilla nodes can do on geometry goes there instead of a custom node. Custom math stays for Arrays on frames, cameras and
  video frames, which aren't geometry.
- **Viewer shortcuts and previews**: Ctrl+Shift+click links a node's first data output to the active Viewer;
  nodes with image outputs show their first picture (Blender's preview collections) in a foldable Preview section.
  The frustum mesh carries frame, capture and the linked camera Arrays as face attributes for the Spreadsheet.

### Patterns used to split nodes (apply to new steps too)
1. **Measure → Array → select → filter**: the expensive measure is its own (baked) node with Array outputs,
   selection and filtering stay instant: Frame Scores (Sharpness) → Rolling Median + Compare → Pick Frames; Multi-view votes (Agree,
   See past) → Compare → Filter Points.
2. **COLMAP building blocks instead of one big step**: pairs → match; map; register; triangulate; bundle adjust.
3. **Generic ops reused across types**: Align/Scale (coordinate frames), Filter (points,
   splats, cameras, frames by a Selection; unlinked = all, a single Boolean = all or none, empty sets allowed and
   refused only by baked nodes), Combine / Merge (frames, pairs, points, depth maps, masks).
4. **Depth building blocks**: render points, monocular depth, fill, prompt, merge, fuse: the notebooks'
   "Prompt depth" step is Covisibility → Render points + Monocular depth → Fill depth → Prompt Depth Anything.
5. **Edited things are Blender objects** feeding a lazy node (Mirrors, Shapes, Align, Manual masks).

---

## 8. Blender-side UI

- Node editor "Splatting"; each node: settings, status line, Bake / Free / Cancel, log tail in the sidebar.
- **Names and tooltips**: Title Case for node, socket and setting names; every socket has a tooltip (socket
  `description`) and every setting a property `description` saying what it does, its unit and its usual value.
  Saved trees pick up renamed labels and tooltips on file load.
- **Parameters**: every result-changing number is a slider (`layout.prop(..., slider=True)`, Int/Float
  properties with soft ranges and units: px, mm, %, °), choices are dropdowns (EnumProperty), switches are
  checkboxes. Defaults = the values the notebooks settled on (their `mo.ui.slider` defaults and saved settings).
- **Performance section**: collapsible, at the bottom of each node that has any; closed by default. Use
  `UILayout.panel()` (collapsible layout panels, Blender 4.1+) if it works inside `draw_buttons`, otherwise a
  boolean property drawn with a disclosure triangle. Also shown in the sidebar (`draw_buttons_ext`). Values left
  at "default" follow the add-on preferences (per machine), so a scene moves between machines cleanly. Not hashed.
  Knobs per node (from the notebooks' hard-coded values):
  | Node | Performance knobs |
  |---|---|
  | Features, Match | GPU index, threads |
  | PatchMatch, COLMAP fusion | RAM cache (`cache_size`, 8 GB here; COLMAP default 32), threads |
  | Monocular depth, Prompt depth | batch size, GPU memory cap, frames read ahead |
  | Voxel fusion | spill buckets (32), spill folder, RAM before spilling, max disk use (≈ 11 GB for 7000 frames) |
  | Multi-view votes | points per GPU chunk (2²³), frames read ahead |
  | Train gsplat | frames read ahead (8), loader threads (4), mirror keep-out chunk (2¹⁷), preview interval |
  | k-NN / Isolation filters | query chunk (500 k), threads |
  | Frame Scores, Pick Frames | decoder threads |
- Objects: mirror planes (plane objects in a "Mirrors" collection), cut-out shapes (empties or primitive
  meshes in a "Cut-outs" collection), alignment empty. Real gizmos, snapping, undo, Ctrl-C/V.
- Mask drawing: capture frames loaded as an image sequence clip; Blender Mask data-block per capture.
- ArUco panel: detected tags with checkbox + thumbnail; click shows the frame (Image Editor).
- Model stats / match graph / training curves: PNGs from workers in the Image Editor + numbers in panels.
- Training: preview image (render | photo) refreshed every few seconds; "Snapshot splats" button loads the
  current Gaussians as native splats.
- First-person navigation: Blender's own walk/fly navigation.
- **Displaying and rendering points.** The Viewer turns Points into a native **PointCloud** object (not a mesh of
  vertices), carrying every per-point attribute: colour, normal, view count, reprojection error, votes, source
  cloud, time. Its look comes from a **Geometry Nodes modifier** the add-on ships ("Splatting point display"),
  whose inputs appear as sliders in the Modifier panel:
  - point size (Set Point Radius; fixed in mm, or scaled by distance to the nearest neighbour);
  - colour by: photo colour, any attribute through a colour ramp (error, view count, votes, height, time, any
    Array on the points), or a flat colour per source cloud;
  - show only: attribute ranges (e.g. view count ≥ 3) and a clip box or section plane, as live previews that
    don't touch the bake (the filter *nodes* are what change the data);
  - shape: native points, or instanced discs/cubes for a different look.
  A material reads the same attributes (Attribute node), so Cycles renders the points as true spheres and EEVEE
  as low-poly spheres, with lighting, depth of field and motion blur, next to native splats and Blender meshes.
  Timed point clouds use the same modifier on each frame's cloud.
- **Live hardware monitor during bakes.** Each worker samples the GPU once a second with `nvidia-smi
  --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv` (ships with the
  NVIDIA driver on Windows and Linux; NVML via `pynvml` is the in-process alternative, ask before installing),
  plus its own numbers (`torch.cuda.memory_allocated` / `max_memory_allocated`, process RAM, disk used by spill
  files, frames/steps per second, ETA), and writes them into `progress.json`. The add-on shows them:
  - on the running node: progress bar (`UILayout.progress`, Blender 4.0+) and one line "GPU 97 % · 9.8/12 GB · 71 °C";
  - in a **Bakes** sidebar panel: every queued/running job with the same numbers and a short history drawn as a
    sparkline (the `gpu` module draws in the panel region, or a small image refreshed by the timer);
  - in the status bar (a draw function appended to `STATUSBAR_HT_header`) while anything is baking.
  Warnings: VRAM above ~90 % or RAM near the limit shows a hint pointing at that node's Performance section.
  Blender's own status bar "Video Memory" option only reports Blender's GPU use, not the workers'.

---

## 9. Lessons to keep (from `CLAUDE.md`; details and numbers there)

- **Frames**: ~5 fps from 60 fps video, never every frame; sharpest frame per interval; sequential overlap ≥ 3 s.
- **Intrinsics prior**: f ≈ 1290 px per 1920 px long side (≈ 1400 with stabilisation); principal point =
  centre of the *actual* frame. Start focal per capture folder.
- **Fresh database** whenever extraction parameters change (the hash does this).
- **> 1000 images: global mapper.** COLMAP's CPU BA switches to an iterative solver above 1000 images and the
  incremental mapper crawls.
- The global mapper places a few frames with 0–2 points far away → anything sized from the camera spread uses
  the **1st–99th percentile**, not min/max; Find lost cameras + Register images fix them.
- COLMAP's Ceres in these builds has **no CUDA**: BA is CPU. Only SIFT extraction/matching and PatchMatch use the GPU.
- PatchMatch: ≈ 8 s per frame for both passes at 800 px, 10 sources → use every 3rd video frame (Filter cameras).
- Depth Anything V2 fused on its own smears nearby objects together → only a hole filler.
- Rendered-point prompts: voxel-sized footprints + 3×3 front test (plain one-cell z-buffer leaked background
  through gaps); only points measured by the frame's most covisible PatchMatch frames (stops leaks through
  blank walls). `.vis` index = position among the MVS workspace model's image ids, ascending.
- Voxel fusion of all frames OOM-killed at 18–19 GB → spill per frame to 32 bucket files (36 B/entry, ≈ 11 GB
  for 7000 frames), merge one bucket at a time.
- Multi-view check removes floaters in dark uniform areas; votes ≈ 50 s for 7000 frames × 2.5–2.9 M points.
- gsplat from a **dense** init: start splats at full nearest-neighbour size (scale 1.0, not MCMC's 0.1).
- gsplat on a walk-through: **SelectiveAdam** (visible Gaussians only) or the scene turns to haze.
- Training frames streamed from disk (8 ahead, 4 threads); keeping 7000 frames in RAM OOM-killed.
- Pose refinement: off by default; lr 1e-4 moves poses ~1 mm for little gain, 1e-3 hurts.
- Splats are +Z up, metres. Most 3DGS viewers expect COLMAP's Y-down; Blender/Unreal are +Z up.
- RAM is the usual limit: design workers to stream, and process frames one at a time.

---

## 10. Milestones

0. **Setup**: add-on skeleton (extension manifest), preferences, Check setup; worker package skeleton; worker env
   on Windows incl. gsplat (verify first, ask before installing).
1. **Bake engine end-to-end** with the first nodes: Media (Videos + Photos) → Frame Scores (Video Frames +
   Sharpness) → Pick Frames (bake writes the frames) → Join → Viewer (Image Editor). Proves subprocess jobs,
   hashes, stale/baked states, queue, cancel, logs, orphaned bakes, Arrays and the math nodes on them.
2. **SfM**: Detect EXIF, Attach Intrinsics (on Frames), Features, pair nodes, Match, Global/Incremental mapper,
   Model stats, Viewer for Cameras/Points. Coordinate frames in handles.
3. **Model editing**: Filter cameras, Find lost cameras, Register images, Triangulate, Bundle adjust, Detect
   markers, Align, Scale, Point Attributes / Distance to Cameras + Filter Points (+ the preset groups), Mirrors, Shapes.
4. **Rasters & masks**: Undistort (frames, masks, depth), Manual masks (decide rasteriser), Masks folder,
   Mirror masks, Shape masks, Combine, Apply.
5. **Dense**: Covisibility, PatchMatch, COLMAP fusion, Render points, Monocular depth, Fill depth, Prompt
   Depth Anything, Merge depth, Voxel fusion, Multi-view votes (+ Filter Points), Join of Points.
6. **Splats**: Training set, Train gsplat (+ preview, snapshot), Isolation / Splat attributes + Filter Splats, Export.
7. **Polish**: plots, docs, node presets (a default tree for a new scene).
8. **4D point clouds** (§13): Features "add to database", retrieval pairs against the scene, Register images
   with scene poses fixed, Smooth camera path, Sync videos, Change mask, Per-frame points, Temporal filter,
   timed Viewer + sequence export. Target: a new 1-minute video placed and turned into animated points in
   minutes, not hours.
9. **4D splats** (§13): per-frame foreground splats over frozen scene splats first; a motion-based method
   (Shape of Motion family) later, after its own research step.

Test each milestone on one of the user's own scenes (e.g. Home) and compare with the notebooks' results
where they exist (point counts, registered frames, PSNR).

---

## 11. To verify before/while building

- COLMAP 4.2.1 **binary** command names and flags: `feature_extractor` (mask path), `matches_importer`
  (pairs list), `image_registrator`, `point_triangulator`, `bundle_adjuster`, global mapper command name,
  `image_undistorter`, `patch_match_stereo`, `stereo_fusion` (mask path), progress output to parse.
  (The Windows `colmap.exe` 4.2.1 CUDA build is in `tmp/colmap/`.)
- Match offers COLMAP's own matchers as modes (sequential + loop detection is the default). Pair nodes and a
  Pairs input are still needed for 4D (each new frame against its top-K scene frames); build them then.
- Pick Frames' bake decodes the video a second time (grabbing up to the last chosen frame). If too slow,
  fuse it with Frame Scores into one bake that keeps the sharpest frame per interval in memory, as the
  notebooks do (picking would then be a setting of that bake and lose its live count).
- Arrays on millions of points: element-wise math in Blender's numpy is fast, but loading a 3 M-float `.npz`
  per redraw is not; the in-memory cache by hash covers it. Check memory with several point Arrays alive.
- Blender 5.3 Python API: importing splats (operator / data API), PointCloud attributes for large clouds
  (millions of points), Mask data-block rasterisation from Python (compositor Mask node per frame vs own
  spline rasteriser), image-sequence clips from frame folders (needs sequential numbering).
- Depth map file format (EXR vs `.npy`/COLMAP `.bin`) and its read speed for 7000 frames.
- Register images on ~7000-frame models: memory and time without a global BA.
- pycolmap CPU wheel on Windows for the worker env (same version as the binary).
- 4D: Features appending to a copy of the scene database (new image ids, scene features untouched);
  `image_registrator` with scene poses fixed; registration speed for ~1800 frames (1 min at 30 fps).
- 4D in Blender: playing a per-frame PLY sequence. Options: Geometry Nodes Import PLY with a path built from the
  frame number (Scene Time → Value to String → Join Strings → Path), whether it re-reads per frame fast enough;
  a frame-change handler that swaps the object's data; an Alembic / point cache the add-on writes. Native
  splats are a PointCloud type (`GAUSSIAN_SPLAT`), so the same options apply to animated splats.
- Sync from file data on phone footage: does `creation_time` mark the start or the end of the recording; are
  file-name times local time or UTC; how far apart two phones' clocks really are (measure with a clap).
- Camera editing: camera background images playing an image sequence in sync with the timeline; principal point
  via camera `shift_x/shift_y`; how many keyframes/objects stay responsive (7000-frame captures).
- Node groups in a custom tree: `bpy.types.NodeCustomGroup` exists (base class for custom group nodes, with a
  `node_tree` and an interface), but group input/output and the interface API for custom trees are poorly
  documented (blender-manual issue #80827) and changed with the 4.0 `NodeTree.interface` rewrite. Prototype it in
  5.3 first; fallback = the add-on's own Module node that references a sub-tree and evaluates it (as Sverchok does).
- 4D splats: which monocular dynamic method has usable code on top of gsplat (Shape of Motion
  `shape-of-motion.github.io`, SE(3) B-spline follow-up `github.com/hhhddddddd/se3bsplinegs`), licence, and
  whether it accepts our poses, depth and masks instead of its own preprocessing.

## 12. Not carried over
marimo, viser viewers and their workarounds, Plotly lineage graph (the node tree is the lineage), WSL path
conversion, `wurlitzer` log capture (workers' own stdout), in-process pycolmap-cuda12 calls, standalone
Depth Anything V2 point clouds (removed: unstable), notebook folder layout and hashes.

---

## 13. 4D: new videos in an existing scene

Packaged as modules (§14): **Place media** covers "Placing a new video" below, **4D points** covers
"Animated point clouds", **4D splats** covers "Animated splats".

**Goal.** The scene (§7) is built once. Later you shoot a new video in the same place, maybe with something
moving in it (a person, a pet, a door), and want animated points or splats of it in the scene's coordinates.
Two things must be fast: **placing** the new video (minutes), and getting **animated points** (minutes). Animated
splats may take longer.

**Why it can be fast.** Almost everything is already known: the scene's poses, points, dense cloud and splats,
and its intrinsics per device. A new video only needs its own camera poses (localization against fixed scene
geometry, no new global reconstruction) and per-frame depth, which the scene can prompt (the static parts of
each new frame are already measured: render the scene's points into it, as Render points does).

### Placing a new video ("shot")
1. **Media → Frame Scores → Pick Frames** in **Even Steps** mode (fixed fps, e.g. 15 or 30; sharpness picking
   breaks even time steps; its bake writes the frames) **→ Attach Intrinsics** (reuse the device's intrinsics; the scene's
   refined values can be copied from the scene Cameras with a "from cameras" mode).
2. **Features** in **add to database** mode: appends the new frames to a *copy* of the scene's matched database
   (scene features and matches are reused, never recomputed).
3. Pairs: **Sequential pairs** within the shot + **Vocab-tree pairs** in **against scene** mode (each new frame
   retrieves its top-K scene frames). **Match** only these pairs.
4. **Register images** with scene poses fixed (`image_registrator`; PnP against the scene's 3D points). No global
   BA, so the scene doesn't move and the shot lands in scene coordinates and metres.
5. **Smooth camera path** (filter node): rejects pose outliers (jumps between consecutive frames, as Find lost
   cameras does) and fills frames that didn't register by interpolating in time (slerp + linear). Option:
   register every N-th frame only, interpolate the rest (faster; fine for slow camera motion).
6. Several simultaneous videos of the same moment (two phones) make 4D far better posed. **Sync videos** node
   (one input per video or photo set, one offset each), in three steps, each shown on the node so you can see
   where an offset came from:
   - **From file data (coarse)**: container `creation_time` and vendor tags (Apple
     `com.apple.quicktime.creationdate` carries the time zone), a timecode track (`tmcd`) if present, EXIF
     `DateTimeOriginal` + `SubSecTimeOriginal` + `OffsetTimeOriginal` for photos, the start time in the file name
     (Samsung `20261202_183501.mp4`, `VID_…`, `PXL_…`, `IMG_…`; patterns as a list in the preferences), and the
     file's modified time as a last resort. A checkbox per source; the node shows which ones agree. Each is
     whole seconds at best, and some phones stamp the **end** of the recording, so the node checks
     start = stamp − duration against the other sources and flags disagreements. Phone clocks are network-
     synced, usually within a second of each other.
   - **From audio (fine)**: ffmpeg extracts mono audio; cross-correlation within a search window around the
     coarse offset (slider, default ±3 s) gives ~1 ms resolution; the node shows the correlation peak's strength
     and falls back to the coarse value when it is weak (silent rooms, wind).
   - **Manual**: an offset slider per video (ms, also frame steps) applied on top; a preview strip shows the
     videos' frames side by side at the same timestamp to check a clap or a door.
   Photos get absolute times the same way, so a photo can be placed at its instant in a 4D sequence.
   Ref for coarse time: `probe_video` (stream/format tags), `read_exif` (01).

### Animated point clouds
1. **Undistort** the shot (frames + cameras, any masks).
2. **Render points** of the cleaned scene cloud into every shot frame → static depth. **Monocular depth** →
   **Fill depth** → **Prompt depth**: Prompt Depth Anything per frame, prompted by the scene's static depth, so
   moving things get depth at the scene's scale.
3. **Change mask**: pixels whose depth is clearly in front of the static depth (slider, % closer) = things not in
   the scene. Combine with **Manual masks** (pick the subject; keyframed splines suit moving objects) or, later,
   an automatic segmenter. Masks are regions; here they mean "keep".
4. **Per-frame points**: back-project each frame's depth inside the subject mask → one cloud per frame (timed
   Points). Static parts are not repeated; the scene provides them.
5. **Temporal filter** (a measure, Flicker, + Filter Points, like the other filters): drop points that flicker (depth disagrees with
   the neighbouring ±N frames after motion), optional smoothing. With synced videos, also fuse the views of the
   same instant (Voxel fusion per time step).
6. **Viewer** plays timed points on Blender's timeline over the static scene; **Export sequence** writes one PLY
   per frame (or a format chosen in §11).

### Animated splats
- **Stage A (per-frame foreground splats):** scene splats frozen (no gradients), new Gaussians initialized from
  each frame's points, trained on that frame's pixels inside the subject mask (outside it the frozen scene
  explains the image), warm-started from the previous frame for temporal stability. Built on gsplat with
  SelectiveAdam like the static trainer. Looks right near the shot's camera path; the back of a moving subject
  is unseen and stays empty unless several synced videos cover it.
- **Stage B (motion model):** one set of Gaussians with motion over time (Shape of Motion: SE(3) motion bases,
  using monocular depth + 2D tracks; follow-ups use B-spline motion). Smoother and complete over time, much
  slower to train; needs its own research step (code, licence, whether it accepts our poses/depth/masks).

### Difficulties to tell the user before building
- One moving camera seeing a moving subject is **ill-posed**: each instant is seen from one viewpoint, so only
  the visible side of moving things exists, and depth for them comes from a learned model. Synced multi-video
  capture is the biggest quality lever.
- Motion blur, rolling shutter and fast motion hurt both localization and depth; uniform-fps frames can't skip
  blurry ones the way the static pipeline does.
- The scene must still match: if furniture moved since the scene was built, the Change mask marks it as
  "moving". A per-shot static-change option (treat it as background) is a later refinement.
- Exposure/white balance differ between shots; Stage A should allow a per-frame colour correction.

### New or changed nodes
| Node | Kind | Change |
|---|---|---|
| Pick Frames | B | Even Steps mode (fixed fps, no Selection needed) |
| Attach Intrinsics | L | + "from cameras" mode (reuse the scene's refined intrinsics per device) |
| Features | B | + "add to database" mode (input: a scene Database; output: a copy with the new frames added) |
| Vocab-tree pairs | B | + "against scene" mode (new frames × top-K scene frames) |
| Register images | B | already: scene poses fixed |
| Sync videos | Li | new: offset per video/photo set from file data (creation time, timecode, EXIF sub-seconds, file name, modified time), refined by audio cross-correlation, plus a manual slider |
| Smooth camera path | Li | new filter: pose outliers, interpolation of missing frames, optional every-N-th registration |
| Change mask | B | new: depth in front of the static depth (slider) → Masks |
| Per-frame points | B | new: depth + keep-masks + cameras → timed Points |
| Flicker | Li | new measure: per point, disagreement across ±N frames (Array) → Filter Points |
| Train 4D splats | B | new: timed Points + frames + masks + frozen scene Splats → timed Splats (Stage A) |
| Viewer, Export sequence | L / B | play and write timed Points / Splats |


---

## 14. Modules (node groups)

A module is a **node group**: a sub-tree of ordinary nodes with group inputs and outputs, shown as one node
at the top level and opened with Tab to edit, like Geometry Nodes groups. Modules reuse the existing nodes;
there is no separate "new video" code path.

- **Scene output** (lazy node at the end of the static tree): bundles the finished scene into one **Scene**
  link (matched database, aligned cameras + intrinsics per device, filtered sparse points, cleaned dense
  points, final splats, planes, shapes). Modules take a Scene input and unpack what they need.
- **Place media** (Scene + Media → Cameras + Frames, timed): Frame Scores → Pick Frames (uniform fps) →
  Join (+ photos) → Attach Intrinsics (from scene cameras) → Features (add to scene DB copy) → Sequential pairs + Vocab-tree pairs (vs scene)
  → Match → Register images (scene poses fixed) → Smooth camera path → Undistort. **Photos use the same module**:
  photos take the Photos output past the video-only nodes (Frame Scores, Pick Frames), and Sequential pairs and
  Smooth camera path pass photos through unchanged;
  each photo is one instant (EXIF `DateTimeOriginal`). Placed photos can also be fed back into the static
  scene (extra training views, densifying a corner the original walk-through missed).
- **4D points** (Scene + placed Cameras + Frames (+ subject Masks) → timed Points): Render points → Monocular
  depth → Fill depth → Prompt depth → Change mask (+ Manual masks) → Combine → Per-frame points → Flicker →
  Filter Points. On photos it gives one point cloud per photo.
- **4D splats** (Scene + placed shot + timed Points + masks → timed Splats): §13 Stage A.
- **Static modules**: the static pipeline can be grouped the same way (Sparse model, Fix & align, Undistort &
  masks, Dense points, Splats), so a scene's top level is about ten nodes; Tab into a module to tune it.
  These double as the "default tree for a new scene" presets (milestone 7).

Behaviour:
- **Exposed settings**: a module shows its most used settings on the group node as sliders (fps, top-K scene
  frames, change threshold, temporal window); everything else is inside. Performance sections stay on the
  inner nodes.
- **Baking**: inner nodes keep their own hashes and bake folders (the group is transparent to hashing);
  the group node shows a summary (all baked / N stale / running with progress) and has Bake / Free for
  everything inside.
- **Instances**: one module, many instances (three new videos = three Place media nodes). Editing a module's
  insides changes every instance, as in Geometry Nodes; "Make single user" for a one-off.
- **Add new media** operator: picks a file or folder and inserts Media + Place media + 4D points wired to the
  scene's Scene output, so placing a new video is one action and one Bake.
- **Synced videos**: Sync videos sits before several Place media instances; 4D points accepts several placed
  shots and fuses views that share a timestamp.
- **Shipping**: modules ship with the add-on as templates (a bundled .blend or built by Python on demand);
  user modules can be saved the same way. Implementation (built): a `NodeCustomGroup` subclass in the add-on tree,
  with the add-on's own Ctrl+G / Tab / Ctrl+Tab / Ctrl+Alt+G (Blender's operators poll false in add-on trees);
  inner nodes are keyed "Group/Node" per instance, and the group node shows and bakes the bakes inside.


---

## 15. Manual camera poses

**Edit cameras** is an ordinary node on any Cameras link (after Register images in the static tree, after
Smooth camera path inside Place media, …). Its output is the input poses plus your corrections, so everything
downstream re-bakes from the corrected poses, and re-baking upstream keeps the corrections.

**Editing in Blender, with built-in tools only:**
- **Show in viewport** creates Blender cameras for the node's frames: one **animated camera per video capture**
  (one keyframe per frame, so moving through the video is scrubbing the timeline) and one camera object per
  photo. Focal and sensor come from the intrinsics, the principal point from the camera's shift. Thousands of
  frames stay light this way; the Viewer's frustum drawing covers the rest.
- **Look through** the camera (Numpad 0): the frame is the camera's **background image** (an image sequence that
  follows the timeline), and the scene's points/splats are in the viewport, so you move/rotate the camera (G, R,
  or walk navigation) until the scene lines up with the photo. Use undistorted frames and cameras; raw frames
  don't match a pinhole view at the edges.
- Video paths: Blender's **Graph Editor / Dope Sheet** on the camera's keyframes, including proportional editing
  over time and Smooth, so fixing one frame can spread a falloff to its neighbours.
- **Reprojection overlay**: the frame's own 2D features and the projected 3D points they observe, drawn in
  the camera view with error lines, so you see whether a correction helped.

**Storage:** corrections are stored on the node per frame name as a small transform relative to the incoming pose
(in the root model frame, §5), with who/when. They are part of the node's hash. The node lists edited frames
(click to jump to one), with Reset per frame or for all.

**Assisted modes (buttons on the node, per selected frame or range):**
- **Refine**: start from the manual pose and let COLMAP finish it: `refine_absolute_pose` with the frame's
  2D–3D matches (or `estimate_and_refine_absolute_pose` with RANSAC when the manual pose is far off).
  Rough by hand, then exact.
- **Pick correspondences**: click a pixel in the frame, then the 3D point it shows (at least 4 pairs) → PnP →
  pose. For frames with too few features to register at all.
- **Use as prior**: instead of a hard override, pass the manual poses downstream as **pose priors**: COLMAP's
  pose-prior bundle adjustment (`PosePrior`, `create_pose_prior_bundle_adjuster`) keeps them near your pose
  with a weight slider while it still fixes small errors.
- **Lock**: edited frames stay fixed in later Bundle adjust / Register images runs.

Verified in pycolmap 4.2.1: `estimate_absolute_pose`, `estimate_and_refine_absolute_pose`, `refine_absolute_pose`,
`PosePrior`, `PosePriorBundleAdjustmentOptions`, `create_pose_prior_bundle_adjuster`.
