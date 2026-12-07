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
- [x] **M1 bake engine**: Media (Videos + Photos) → Frame Scores (Video Frames + Sharpness) → Pick Frames (bake writes the picked frames) → Join of Frames (+ photos) → Viewer. Merkle hashes (per output), missing/stale/queued/running/baked/failed states, node colours, dependency-ordered baking, one GPU job + N CPU jobs, cancel (kills the process tree), logs, history, orphaned bakes, live GPU/RAM monitor (node, sidebar, status bar).
- [x] **Parameters and utilities**: numeric node settings are input sockets (typed in, or linked like shader sockets); utility nodes Value, Integer, Boolean, Math, Clamp, Map Range, Compare, Boolean Math, Switch, Float to Integer. A linked value hashes like the same typed value. Tooltips on every socket and setting.
- [x] **Arrays**: one number per element of a domain (Sharpness per decoded frame); the math nodes work on them per element (diamond sockets), Rolling Statistic over neighbours; arrays of different data refuse to mix. The blur test is built from them (Sharpness ≥ 0.6 × Rolling Median → Pick Frames' Selection).
- [x] **Viewer plots and Transform Frames**: the Viewer takes any number of links and plots Arrays with matplotlib (in the worker's Python, in the background), stacked one panel per array; several image inputs (Frames, Views, Depth Maps, …) show the same frame of each side by side with captions (matched by capture and file name; Blender's imbuf + blf compose them); Transform Frames crops, flips, rotates in quarter turns and scales frames (baked JPEGs).
- [x] **gsplat CUDA kernels on Windows**: gsplat 1.6.0 from the commit of gsplat PR #1055 (CUDA 13 + MSVC fixes, unmerged upstream), built by `tools/build_gsplat.ps1`; `tests/test_gsplat.py` renders and backpropagates on the GPU. The 1.5.3 release fails to link with torch 2.15 + CUDA 13.5 + MSVC 14.52 (LNK2001 on its explicitly instantiated `launch_*` templates).
- [x] **M2 SfM, first part**: Attach Intrinsics (camera model + start focal per chain) → Features (COLMAP `feature_extractor`, one call and one camera per capture, DSP-SIFT on by default) → Match (copy of the database; COLMAP's sequential + loop detection, exhaustive or vocab-tree matcher; match-matrix plot) → Global Mapper or Incremental Mapper (largest model kept, health numbers on the node: registered share, reprojection error, track length, focal per capture vs its start). The Viewer shows Cameras as frustums and Points as a native point cloud in the 3D viewport. Detect EXIF reads the photos' focal (Pillow) and splits photo captures by device + size; Attach Intrinsics can take the focal From EXIF, and Transform Frames keeps it in step with its crop/scale, in the link and in the EXIF it writes into its frames. The Viewer's Show Frame Attributes writes a frame's capture, size, time, EXIF and intrinsics over the image. Pick Frames, Transform Frames and Resize Frames (one long side, or W × H with crop to fill, never enlarging) write JPEG or lossless PNG. Still to come in M2: pair nodes, a Model Stats node.
- [x] **M3, first part**: Point Attributes (reprojection error, view count and triangulation angle, stored with the mapper's points and read instantly from any Points, filtered ones included) and Distance to Cameras (distance outside the camera area, for any Points), as Arrays on the Points → Compare / Boolean Math → Filter Points (instant, chains); Set Point Colour (one colour, or per point from a vector Array); vector Arrays with Combine XYZ, Separate XYZ and Vector Math; Array Statistic (mean, median, min, max, percentile, … of an Array, whole or per group); Float Curve (Blender's curve editor on numbers or Arrays); the Viewer shows exactly the points it is given, colours them by a linked Array on request, and puts its objects back in place on every refresh.
- [x] **Find Lost Cameras**: Jump (from the neighbouring frames of the same video, as a share of the scene size) and Points Seen (from the points' tracks), as Arrays on the Cameras, one group per capture, instant.
- [x] **Register Images, Detect Markers, Align, Scale**: Register Images drops the selected frames (e.g. Find Lost Cameras → Compare) and registers them again plus any frame no model has, kept poses fixed (pycolmap, CPU). Detect Markers finds ArUco tags in every frame and triangulates their corners; the Viewer labels them by id. Align (an Empty you place and turn, or one or more markers) and Scale (printed marker size, or a factor) take any of Cameras, Points and Markers and change only the coordinates the links carry: instant, nothing rewritten. The Viewer draws markers as red corner brackets with a "#id".
- [x] **Hand edits of the camera set**: the Viewer's Look Through Camera (a Blender camera at the shown frame, COLMAP intrinsics, the original image as background) and Show Frustums; Pick Cameras (typed frame numbers, frustums selected in Edit Mode, or the shown frame) → Register Images, which can also Only Remove them.
- [x] **Triangulate and Bundle Adjust**: COLMAP's point triangulator with every pose fixed (from scratch or extending the tracks), and a whole-model bundle adjustment (poses, focal, principal point, distortion by switch; robust loss; gauge fixed so Align / Scale still fit; Ceres' direct solver above 1000 frames, ≈ 4× faster there).
- [x] **Filter Cameras**: an instant subset of the frames (a Selection: Capture Selection, Index → Modulo → Compare, Pick Cameras, …) as a kept-frame mask that the Viewer and every node reading Cameras honour; baked nodes work on the model with only those frames.
- [x] **Splats, first version**: Undistort (COLMAP's image undistorter on the linked Frames, cameras rescaled to their size first) → **Views** (frames + matching pinhole cameras in one link; Resize Frames resizes them, cameras included) → Train Splats (gsplat MCMC + SelectiveAdam from the Points, held-out PSNR, `splats.ply` in the bake) → Viewer (Blender 5.3's own Gaussian splats, all SH bands, updated live while training every *Update Every* steps). Sample scene: 7000 steps in 2.6 min, held-out 23.8 dB; at 1600 px, 10 000 steps, 2 M Gaussians: 5.5 min, 24.8 dB.
- [x] **Dense, first part (AI depth)**: Monocular Depth (Depth Anything V2) and Render Points (the Points seen from each frame; SfM points: only the ones the frame observed) or PatchMatch (COLMAP's CUDA binary, photometric + geometric pass) → Fill Depth (holes filled by the relative maps, fitted per frame) → Prompt Depth (Prompt Depth Anything) → Fuse Depth (voxel fusion, spilled to 32 bucket files) → Volume → Volume to Points. Depth maps are float16 `.npy` per frame (the worker's OpenCV has no OpenEXR); the Viewer shows them coloured. Model weights download once into the Model Cache (`tmp/models` in a dev checkout). The Viewer's Show as Dots draws Splats as plain points.
- [x] **Blender conventions**: Mute (M) passes a node's input through; node groups (Ctrl+G, Tab / Ctrl+Tab to enter and leave, Ctrl+Alt+G to ungroup, Add → Group) whose inner nodes keep their own bakes; Ctrl+Shift+click links a node to the Viewer; thumbnails on nodes with image outputs (folded under Preview, switched by Show Preview); Preview and Performance fold like panels; the Viewer's frustum mesh carries frame, capture and the linked camera Arrays as face attributes for the Spreadsheet; the Add menu separates data nodes from the generic ones below.
- [x] **Geometry Nodes node**: runs a vanilla Geometry Nodes group on Points, Splats or a Volume inside Blender and bakes the result as the same type, a Mesh or Points (`points.npz` / `splats.ply` / `voxels.npz` / `mesh.npz`), so selections and edits on geometry can use Blender's own nodes. The group's inputs (objects, sliders) are drawn on the node; the objects it reads, mesh vertices included, are in the hash. Presets: Keep / Remove Inside Mesh on Points, Splats or a Volume (the node's Type; Mesh to SDF Grid of the closed meshes in a collection, their union; Splats test their centre, with a Margin in σ to also drop splats crossing the surface), Remove Small Blobs (blobs under Min Voxels, voxels up to Gap empty voxels apart count as one blob) and Volume to Mesh (fill gaps, smooth, Grid to Mesh, coloured by the nearest voxel); Add to Scene makes an editable object of a baked Mesh.
- [x] **Train → filter → train**: Train Splats continues from linked Splats instead of Points (every Gaussian kept, all SH bands from the first step, positions at a small constant learning rate).
- [x] **Volume**: Fuse Depth outputs its voxels as a Volume link; the Viewer shows it as a native Volume object (`volume.vdb` written by Blender's bundled openvdb: grids density, views, color); Volume to Points (+ Voxel Size), Volume Attributes → Filter Volume, Volume Boolean (Intersect / Union / Difference) and Sample Volume (inside / view count / colour of the voxel each point falls into, as Arrays on the Points). Multi-view Votes scores every voxel (or point) by the depth maps: Full, Empty and Empty Share = the share of voting frames that see past it, so Compare → Filter Volume cuts out blobs that most frames see through.
- [ ] M2 rest · M3 rest (mirrors, shapes) · M4 rasters & masks · M5 dense rest (Covisibility, COLMAP fusion, Merge depth) · M6 splats · M7 polish · M8 4D points · M9 4D splats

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

## Link types

Every link carries a small JSON handle (paths into a bake folder plus a few numbers), never the data itself.
Baked nodes write the data once; lazy and light nodes (Align, Scale, Filter Points, Filter Cameras, …) only change
the handle, so they are instant.

| Type | What it carries |
|---|---|
| **Media** | The scene's videos and photos as found on disk (one capture per video, one per photo folder and device). |
| **Video Frames** | Every decoded frame of each video: time and index, no pixels (Frame Scores). Pick Frames chooses from them. |
| **Frames** | Image files, one folder per capture, plus per capture: size, frame times, EXIF, start intrinsics. Raw (as shot) pixels. |
| **Database** | A COLMAP database: cameras, frames, SIFT features, and after Match the verified matches. |
| **Cameras** | A COLMAP model's registered frames: poses, intrinsics (with lens distortion), image names (`cameras.npz` + the model folder), the coordinate frame (Align / Scale) and an optional kept-frame mask (Filter Cameras). |
| **Views** | Frames together with cameras that match them pixel for pixel: undistorted pinhole cameras plus their image files, from one bake (Undistort, Resize Frames). What training and dense stereo read. |
| **Points** | A 3D point cloud (`points.npz`: position, colour, per-point attributes, tracks) in the coordinates of its Cameras, with an optional kept-point mask (Filter Points). |
| **Markers** | ArUco markers: id and the four corners in 3D. |
| **Depth Maps** | One depth map per frame of Views (`depth/<capture>/<frame>.npy`, float16, 0 = no data): *relative* (Monocular Depth: inverse depth, no scale) or *metric* (model units). |
| **Volume** | Voxels on a regular grid (Fuse Depth): one row per active voxel (`ijk` index, view count, colour, mean position) and the voxel size, in the Views' coordinates. Shown as a Volume object (`volume.vdb`, grids density, views, color). |
| **Mesh** | A polygon mesh (`mesh.npz`: vertices, faces, `Col` per vertex) in its source's coordinates, from the Geometry Nodes node (e.g. Volume to Mesh). Shown as a mesh object. |
| **Splats** | Trained Gaussians: `splats.ply` (standard 3DGS PLY, which the Viewer reads too) and the checkpoint. |
| **Array** | One number (or vector) per element of a domain: per frame of Video Frames or Cameras, per point of Points; grouped per capture. Measures (sharpness, reprojection error, distance, …) feed Math / Compare into a **Selection** (a boolean Array). |
| **Float**, **Integer**, **Boolean**, **Vector**, **Color** | Plain numbers between nodes: Blender's own value sockets. A parameter's min/max is checked when the node runs. Diamond sockets also take an Array and work per element. |
| **Any** | The Viewer's input: shows whatever is linked. |

Planned: Planes (mirrors), Shapes (cut-outs), Masks, Neighbours, Scene (BLENDER_PLAN.md §5).

## Nodes

B = baked in a worker (Bake button, result kept on disk); L = light (computed in Blender, cached); Z = lazy (no
computation, only the handle changes). Array inputs that go with data (Selection, Held Out) also take a single value,
e.g. a Boolean: it applies to every element of that data, and a field: Random Value with no data linked, alone or
through Math/Compare, is drawn for that data's elements (like Geometry Nodes fields).

**Input & Frames**
| Node | | In → Out | What it does |
|---|---|---|---|
| Media | L | → Media, Frames | A video, a photo or a folder of them. Photos are Frames already; videos go to Frame Scores. |
| Frame Scores | B | Media → Video Frames + sharpness Array | Decodes each video once: every frame's time and sharpness. |
| Pick Frames | B | Video Frames (+ Selection) → Frames | The sharpest frame per 1/N s (among the selected ones), written as JPEG or PNG. |
| Filter Frames | L | Frames (+ Selection) → Frames | The frames a Selection marks (Index → Modulo → Compare, Capture Selection, a Boolean); same files, shorter list, captures with none kept left out (unlinked: all). |
| Transform Frames | B | Frames → Frames | Crop, flip, rotate, scale (before anything measures the frames). |
| Resize Frames | B | Frames and/or Views → same | One size for all: a long side, or width × height (crop to fill or fit). On Views the cameras are resized with the pixels. |

**Sparse Reconstruction**
| Node | | In → Out | What it does |
|---|---|---|---|
| Detect EXIF | B | Frames → Frames | Photos' make, model and focal; photo captures split by device and size. |
| Attach Intrinsics | Z | Frames → Frames | Camera model and start focal per capture (or from EXIF). |
| Features | B | Frames → Database | COLMAP SIFT features into a fresh database, one camera per capture. |
| Match | B | Database → Database | Sequential + loop detection (or exhaustive / vocab tree), verified matches, match-matrix plot. |
| Global Mapper | B | Database → Cameras, Points | All frames at once (GLOMAP); the choice above 1000 frames. |
| Incremental Mapper | B | Database → Cameras, Points | One frame at a time; robust on small sets. |

**Model Editing**
| Node | | In → Out | What it does |
|---|---|---|---|
| Find Lost Cameras | L | Cameras (+ Points) → Jump, Points Seen Arrays | Finds frames the mapper placed far off. |
| Pick Cameras | L | Cameras → Selection | Frames picked by hand (typed, or from the 3D view). |
| Filter Cameras | L | Cameras (+ Selection) → Cameras | The frames a Selection marks, as a kept-frame mask (unlinked: all). Every N-th frame: Index → Math Modulo N → Compare = 0; some captures: Capture Selection; Boolean Math And combines them. |
| Register Images | B | Database + Cameras (+ Points, Selection) → Cameras, Points | Drops the selected frames and registers them (and missing ones) again against the fixed model; or Only Remove. |
| Triangulate | B | Database + Cameras (+ Points) → Cameras, Points | New points with every pose fixed. |
| Bundle Adjust | B | Cameras (+ Points) → Cameras, Points | Refines poses, intrinsics and points together (gauge fixed). |
| Detect Markers | B | Cameras → Markers | ArUco tags found and their corners triangulated. |
| Align | L | Cameras / Points / Markers → same | Origin and axes from an Empty or from markers; only the coordinate frame changes. |
| Scale | L | Cameras / Points / Markers → same | Metres from the printed marker size, or a factor. |

**Points**
| Node | | In → Out | What it does |
|---|---|---|---|
| Point Attributes | L | Points → error, views, angle Arrays | The values stored with the points. |
| Distance to Cameras | L | Points + Cameras → Array | How far each point lies outside the walked area. |
| Filter Points | L | Points (+ Selection) → Points | Keeps the selected points (a mask: instant; unlinked: all). |
| Set Point Colour | L | Points (+ colour Array) → Points | Viewer colours. |

**Dense**
| Node | | In → Out | What it does |
|---|---|---|---|
| Undistort | B | Frames + Cameras → Views | COLMAP's undistorter: pinhole cameras and their frames; cameras first scaled to the linked frames' size. |
| PatchMatch | B | Views → Depth Maps | COLMAP's PatchMatch stereo (CUDA binary): measured depth where the photos agree, at Max Image Size; geometric consistency pass on by default. ≈ 8 s per frame at 800 px: use a subset (Filter Cameras before Undistort). |
| Render Points | B | Points + Views → Depth Maps | The points' depth from each frame at 256 px (prompt size); Seen Points Only uses the SfM tracks, else a z-buffer with Point Size footprints. |
| Monocular Depth | B | Views → Depth Maps (relative) | Depth Anything V2 (Small / Base / Large) per frame. Only a hole filler. |
| Fill Depth | B | Depth Maps (measured) + Depth Maps (relative) → Depth Maps | Measured maps averaged down to Long Side (256), holes filled by the relative depth fitted per frame (scale + shift of inverse depth, robust): a hole-free prompt. |
| Prompt Depth | B | Views + Depth Maps (prompt) → Depth Maps | Prompt Depth Anything (Small / Large): sharp full-frame depth at the prompt's scale. |
| Fuse Depth | B | Depth Maps + Views → Volume | Back-projection (depth edges dropped), one voxel per Voxel Size cube seen by ≥ Min Views frames, with its colour, view count and mean position; Volume to Points for Points. Saved Fuse Depth nodes with a Points output get a Volume to Points node in its place. |
| Multi-view Votes | B | Volume or Points + Depth Maps + Views → Full, Empty, Empty Share (Arrays) | Every frame's depth votes on every voxel (its mean position) or point: full when its depth there is within Tolerance (5 %), empty when even the nearest depth in the 3×3 around is farther by Free Margin (10 %); hidden, off-frame or no-data pixels don't vote. Empty Share = Empty ÷ (Full + Empty), 0 without votes. GPU. Then Compare → Filter Volume / Filter Points (instant). |
| Volume to Points | L | Volume → Points, Voxel Size | One point per active voxel (mean position, colour, view count); Voxel Size = the grid's spacing in scene units. |
| Volume Attributes | L | Volume → Array ×2 | View Count and Colour of each voxel, for Compare → Filter Volume. |
| Filter Volume | L | Volume (+ Selection) → Volume | Keeps the voxels the Selection marks true (a mask over the same file, like Filter Points); every Volume node and the Viewer read only those. |
| Volume Boolean | B (in Blender) | Volume 1 + Volume 2 → Volume | Intersect / Difference: Volume 1's voxels whose centre is inside / outside Volume 2 (any grids); Union: the voxels of both on one grid (same Voxel Size and coordinates), the better-seen one where both have it. |
| Sample Volume | L | Points + Volume → Array ×3 | Inside (the point's voxel is active), View Count and Colour of the voxel each point falls into (Align / Scale followed), for Compare / Filter Points. |

**Splats**
| Node | | In → Out | What it does |
|---|---|---|---|
| Train Splats | B | Views + Points or Splats → Splats | gsplat (MCMC, SelectiveAdam) at the Views' size; held-out PSNR on the frames the optional Held Out selection marks (e.g. Index → Modulo 8 → Compare = 0), preview image; Update Every N steps shows the splats in the Viewer while training. |
| Splat Attributes | L | Splats → Array ×4 | Opacity, Size (largest σ, scene units), Flatness (smallest ÷ largest σ) and Colour (vector) of each Gaussian, for Compare → Filter Splats. |
| Neighbour Distance | B | Splats or Points → Array | Mean distance to the K nearest neighbours (KD-tree in a worker): large = isolated floaters. Notebook 03's cut-off = Array Statistic mean + 2 × std. |
| Filter Splats | L | Splats (+ Selection) → Splats | Keeps the Gaussians the Selection marks true (a mask over the same file, instant); the Viewer and Environment from Splats use only those. Unlinked: all. |
| Environment from Splats | B | Splats + an Empty → Environment | A 360° HDR of the splats seen from the Empty (gsplat cube → equirectangular), as lighting for meshes placed in the scene; Use as World puts it in the World. |

**Values, Math, Vector**: Value, Integer, Boolean · Math, Clamp, Map Range, Compare, Boolean Math, Switch, Float to
Int, Rolling (median/mean/min/max over neighbours), Array Statistic, Float Curve · Combine XYZ, Separate XYZ,
Vector Math. All work on single numbers or per element on Arrays.

**Utility**
| Node | | In → Out | What it does |
|---|---|---|---|
| Index | L | Data (Points, Splats, Cameras, Views, Frames or Video Frames) → Array ×2 | Index (0, 1, 2, … over all) and Capture Index (restarting at 0 in each capture) per point or frame, for Math/Compare selections such as every N-th frame. |
| Capture Selection | L | Data (Cameras, Views, Frames or Video Frames) → Array | Yes for the frames of the captures ticked in its dropdown (none ticked: all). On Video Frames it limits Pick Frames to those captures. |
| Random Value | L | (Points or Cameras) → Array or field | A random value per element from a seed: Boolean with a Probability (a Selection: Filter Points keeps a random share), Float (Uniform Min–Max, Normal, Exponential, Log-Normal), Integer (Uniform Min–Max, Poisson). With nothing linked it is a field, made on the data of the node it reaches. On Points the values are drawn over the whole points file, so each point keeps its value through earlier filters. |
| Join | L / B | Frames…, Cameras… or Points… → the same type (Points: + Source Array) | Type picks what it joins, like Geometry Nodes' Join Geometry. Frames: captures into one link, each capture its own camera (instant). Cameras: the frames any input keeps, one model (e.g. Filter Cameras of the photos + Filter Cameras of every 3rd video frame; instant). Points: one points file, kept points only, each input's coordinate frame applied, attributes kept where present, Source = which input each point came from (baked). Saved Combine Frames / Merge Points nodes become Joins. |
| Geometry Nodes | B (in Blender) | Points, Splats or Volume → the same type, Mesh or Points | Runs the chosen Geometry Nodes group (vanilla nodes: Delete Geometry, Named Attribute, Compare, Object Info, Mesh to SDF Grid, Grid to Mesh, …) on the data (a point cloud, or a Volume object with the grids density, views, color) and bakes what comes out; the attributes (splat ones included) come back with it. A Volume comes back as the active voxels of the group's `density` grid with density > 0.5, on the input's grid (views and colour sampled from its grids, mean positions kept). The group's inputs are drawn on the node like a modifier's. New makes a pass-through group; the preset menu adds Keep Inside Mesh, Remove Inside Mesh (for the node's Type: Points, Splats or Volume), Remove Small Blobs and Volume to Mesh. Add to Scene: an editable object of the baked Mesh. |

Viewer: images and plots in the Image Editor; Cameras and Views as frustums (Look Through Camera puts
a Blender camera at a frame with its photo behind), Points as a point cloud (coloured by an Array on request),
Markers as red brackets with their id, Splats as Blender's own Gaussian splats (a point cloud of type 3D Gaussian
Splat; while Train Splats runs, its latest snapshot; Show as Dots: plain points in the base colour, opacity ≥ 0.1),
Depth Maps in the Image Editor (near warm, far cool, no data black), Volumes as Volume objects (Principled Volume
in the `color` grid's colours, emitting them, and dense enough that one voxel is nearly opaque in Solid mode and
renders whatever the voxel size), Meshes as mesh objects coloured by `Col`.

**Groups**: Ctrl+G groups the selected nodes (links across the edge become group inputs and outputs), Tab enters
the active group, Ctrl+Tab leaves it, Ctrl+Alt+G ungroups; Add → Group adds Group Input / Output and existing
groups. Every instance bakes its inner nodes on their own hashes; the group node shows their state and bakes them.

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
