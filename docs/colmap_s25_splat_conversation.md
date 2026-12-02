# COLMAP + Gaussian splatting from Galaxy S25 video: conversation export

*Exported 30 November 2026*

---

## 1. Feature extraction parameters for S25 main-camera video

**User:** For a video shot on the main camera of S25, what are the COLMAP parameters I need to use for feature extraction? *(follow-up: 1920x1080 btw)*

**Claude:**

For 1920×1080 frames from the S25's 1× camera:

```bash
colmap feature_extractor \
  --database_path db.db \
  --image_path frames \
  --ImageReader.single_camera 1 \
  --ImageReader.camera_model OPENCV \
  --ImageReader.camera_params "1290,1290,960,540,0,0,0,0" \
  --SiftExtraction.max_num_features 8192 \
  --SiftExtraction.estimate_affine_shape 1 \
  --SiftExtraction.domain_size_pooling 1
```

> **Note added at export:** the `960,540` principal point assumes landscape frames. The footage turned out to be portrait (see section 6), where it must be `540,960`.

**Why these settings**

- **`single_camera 1`**: every frame comes from the same lens at the same settings, so they should share one set of intrinsics. Without this, COLMAP fits a separate camera to each frame, which is much less stable.
- **`camera_params`**: this matters most for video. Extracted frames have no EXIF data, so COLMAP guesses a focal length of 1.2 × 1920 ≈ 2300 px. That's about double the real value, which can wreck the start of the reconstruction. Where 1290 comes from:
  - The main camera has a 50 MP ISOCELL GN3 sensor (1/1.56", 1.0 µm), 24 mm equivalent, f/1.8, and a real focal length of 5.4 mm.
  - The sensor is about 8.16 mm wide. A 16:9 video crop keeps the full width, so f ≈ 5.4 / 8.16 × 1920 ≈ 1270 px.
  - Working from the 85° FOV spec (diagonal, 4:3) instead gives about 1310 px. So 1270–1310 is the range, and 1290 is the middle.
  - **If video stabilisation was on**, the software crops the frame, so use about 1400–1500 instead. Bundle adjustment refines the value either way; it just needs a reasonable starting point.
- **`OPENCV` model**: Samsung's processing already corrects most lens distortion, so starting the distortion values at 0 is right. COLMAP fits whatever distortion is left. `SIMPLE_RADIAL` would also work. For a Gaussian splat, run `image_undistorter` afterwards to get PINHOLE images.
- **Affine shape + domain size pooling (DSP-SIFT)**: compressed 1080p frames don't produce many good features, and these two options help a lot. They only run on the CPU, so extraction is slower. If that's too slow, drop both and use default GPU SIFT.
- **`max_image_size`**: leave it alone. The default is 3200, and 1080p is well under it.

**Before extraction**
- **Frame sampling**: take about 2–4 frames per second, not every frame: `ffmpeg -i in.mp4 -vf fps=3 -qscale:v 2 frames/%05d.jpg`. Remove blurry frames.
- **Matching**: use `sequential_matcher`, with loop detection on if you return to the same spots.

**When recording**
- Use Pro Video mode, lock focus and exposure, and stay at exactly 1×. Zoom and focus changes alter the focal length.
- Turn off Super Steady (ideally video stabilisation in general) and HDR10+. Software stabilisation warps each frame differently. Optical stabilisation (OIS) is fine.
- If you can, shoot 4K (the S25 does 2160p at 60 fps). At 3840 wide, the focal-length estimate doubles to about 2580 px.

If your COLMAP version complains about a flag, check `colmap feature_extractor -h`. Recent releases renamed some options, but the `ImageReader.*` and `SiftExtraction.*` flags still exist.

---

## 2. Matching parameters

**User:** Then any special params to use for matching?

**Claude:**

Mostly you choose the matcher and set guided matching.

**Sequential matcher** (the usual choice for video):

```bash
colmap sequential_matcher \
  --database_path db.db \
  --SequentialMatching.overlap 15 \
  --SequentialMatching.quadratic_overlap 1 \
  --SequentialMatching.loop_detection 1 \
  --SequentialMatching.loop_detection_period 10 \
  --SequentialMatching.loop_detection_num_images 50 \
  --FeatureMatching.guided_matching 1
```

- **`overlap`**: each frame is matched to this many neighbours on each side. Default 10. At 2–4 fps sampling, 10–20 frames is about 3–5 seconds of footage. Go higher if you move slowly or the scene has little texture.
- **`quadratic_overlap`**: also matches frames 2, 4, 8, 16… positions apart. Cheap; keep it on.
- **`loop_detection`**: turn on if you come back to places you've already filmed. Uses a vocabulary tree to find revisits; without it the sequence drifts. Runs every 10 frames and retrieves 50 candidates (should be well above the overlap). You may need `--SequentialMatching.vocab_tree_path`; recent versions changed the tree format, so check `colmap sequential_matcher -h`.
- **`guided_matching`**: goes with DSP-SIFT/affine extraction. COLMAP's FAQ recommends it; it gets more matches out of weak 1080p frames.

**Or exhaustive matching, if you have few frames.** Under roughly 300–500 frames, `exhaustive_matcher` on the GPU is practical at 1080p. Most robust: loop closures come automatically and no vocabulary tree is needed. Use the same guided-matching flag.

**Leave alone:** ratio test, max distance, `TwoViewGeometry.*` RANSAC settings, and `max_num_matches`.

**Flag names by version:** in COLMAP 3.12+ (including 4.x), matching options are `FeatureMatching.*` (e.g. `--FeatureExtraction.use_gpu 0`, `--FeatureMatching.use_gpu 0`). Older versions use `SiftMatching.*`.

---

## 3. All cameras point the same way at a far-away cloud

**User:** So I've started the reconstruction but all the frames look like they're pointing at the same direction at a far away cloud of points.

**Claude:**

That usually means the camera didn't move enough between frames, or the focal length went wrong. How to tell which:

**1. Check whether the cameras actually move.** Zoom in on the cluster of camera icons.
- If they form a path, the reconstruction may be fine and the scene is just deep compared with how far you moved.
- If they all sit at one point and only rotate, you were panning from a fixed spot: no parallax. You'd need to reshoot while moving sideways or orbiting.
- Walking straight toward something far away is also weak geometry; sideways motion is better.

**2. Check the focal length.**
```bash
colmap model_converter --input_path sparse/0 --output_path sparse/0_txt --output_type TXT
```
fx in `cameras.txt` should be around 1290 (about 1450 with stabilisation). If it drifted to e.g. 400 or 4000, hold intrinsics fixed for now:
```bash
--Mapper.ba_refine_focal_length 0 \
--Mapper.ba_refine_principal_point 0 \
--Mapper.ba_refine_extra_params 0
```
Refine them later in a final `bundle_adjuster` run.

**3. Check how many frames registered and whether there are other models** (`sparse/1`, `sparse/2`…). Run `colmap model_analyzer --path sparse/0`. Under about 1 px error with tracks longer than 3 is healthy.

**If the capture itself is fine:**
- `--Mapper.init_min_tri_angle` 16 (default) or higher, e.g. 24, to force a wider starting pair.
- Choose the starting pair yourself with `--Mapper.init_image_id1 / init_image_id2`.
- Mask the sky with `--ImageReader.mask_path`.
- Try the global mapper (`colmap global_mapper` in 4.x, or GLOMAP).

---

## 4. Positions look right, rotations don't

**User:** I was walking around the room. The position looks right, but the rotation and the resulting point cloud don't look right at all.

**Claude:**

If positions look right but cameras all point roughly the same way and points sit in a far-off clump, the focal length COLMAP uses is almost certainly much too large. Assuming a longer lens squashes every rotation toward one direction and stretches depth by the same factor.

**Check:** fx in `cameras.txt`. If it's well above ~1300 (e.g. close to 2304, COLMAP's default guess), the prior wasn't applied or got overwritten.

**Ways that happens:**
- **Reused database.** `feature_extractor` skips images already in the database, so new parameters were never used. Delete `db.db` and rerun extraction and matching.
- **Portrait frames (1080×1920).** Then the principal point should be `540,960`, not `960,540`.
- **Bundle adjustment drifted the focal length upward.**

**What to do:** delete the database, rerun extraction with the right parameters, rerun matching, then the mapper with intrinsics locked:
```bash
colmap mapper --database_path db.db --image_path frames --output_path sparse \
  --Mapper.ba_refine_focal_length 0 \
  --Mapper.ba_refine_principal_point 0 \
  --Mapper.ba_refine_extra_params 0
```

**If fx is already ~1290 and it still looks wrong,** check whether you're viewing in something other than the COLMAP GUI. The rotation in `images.txt` rotates world points into the camera frame; the camera's orientation is its inverse (Rᵀ, camera centre −Rᵀt).

---

## 5. Portrait frames

**User:** The frames are indeed portrait.

**Claude:**

That comes from my earlier suggestion: `960,540` is the centre of a landscape frame. On 1080×1920 it puts the assumed centre near the right edge and far above the real centre. COLMAP doesn't refine the principal point by default, so the solver compensated with wrong rotations.

**Correct parameters for 1080×1920 portrait:**
```
--ImageReader.camera_params "1290,1290,540,960,0,0,0,0"
```
Focal length stays ~1290 px; only the centre swaps.

**Option 1:** delete `db.db` and rerun extraction and matching.

**Option 2:** fix the camera in the existing database (back it up first):
```bash
cp db.db db_backup.db
python3 -c "
import sqlite3, numpy as np
db = sqlite3.connect('db.db')
p = np.array([1290,1290,540,960,0,0,0,0], np.float64).tobytes()
db.execute('UPDATE cameras SET params=?, prior_focal_length=1', (p,))
db.commit()
print(db.execute('SELECT camera_id, model, width, height FROM cameras').fetchall())
"
```
Then delete `sparse/` and rerun the mapper with intrinsics locked. If the room looks right, run a final `bundle_adjuster` pass with focal length and distortion refinement on, principal point fixed.

---

## 6. Still the same issue

**User:** Same issue still :(

**Claude:** Three checks:

**1. Did the database fix take effect?**
```bash
python3 -c "
import sqlite3, numpy as np
db = sqlite3.connect('db.db')
for r in db.execute('SELECT camera_id, model, width, height, params FROM cameras'):
    print(r[:4], np.frombuffer(r[4], np.float64))
"
```
Expect one row, model `4` (OPENCV), `1080 1920`, 8 values starting `1290 1290 540 960`. If the model is `2` (SIMPLE_RADIAL), my script wrote 8 numbers into a 4-parameter camera; start over. If there are many rows, `single_camera` didn't apply; start over.

**2. Let COLMAP self-calibrate** in a fresh database with no camera parameters (`--ImageReader.single_camera 1 --ImageReader.camera_model SIMPLE_RADIAL`), then match and map, and see what fx it lands on.

**3. Where are you viewing it?** Positions right with rotations wrong is the classic sign of a viewer using the wrong camera convention.

**User:** 1. `(1, 4, 1080, 1920) [1400. 1400. 540. 960. 0. 0. 0. 0.]` 2. I ran the extractor and it guessed 2304px.

**Claude:** The database is correct (1400 px is reasonable with stabilisation on). 2304 is only COLMAP's default starting guess (1.2 × 1920). The useful number is what the mapper settles on, so run the mapper on `test.db` and convert to text. If it lands around 1300–1600 and looks right, use the self-calibrated run. If it still looks wrong, the cause is the footage, matches or viewer.

---

## 7. Windows paths (PowerShell)

**User:** Adjust the COLMAP path to `C:\Users\Eugene\Downloads\colmap-x64-windows-cuda\bin\colmap.exe` and db and images to `./test.db` and `./images`.

**Claude:**

```powershell
$colmap = "C:\Users\Eugene\Downloads\colmap-x64-windows-cuda\bin\colmap.exe"

# 1. Feature extraction (skip if you already ran it on test.db)
& $colmap feature_extractor `
  --database_path ./test.db `
  --image_path ./images `
  --ImageReader.single_camera 1 `
  --ImageReader.camera_model SIMPLE_RADIAL

# 2. Matching
& $colmap sequential_matcher `
  --database_path ./test.db `
  --SequentialMatching.overlap 15 `
  --SequentialMatching.quadratic_overlap 1 `
  --FeatureMatching.guided_matching 1

# 3. Mapping (the output folder has to exist first)
mkdir sparse_test -Force
& $colmap mapper `
  --database_path ./test.db `
  --image_path ./images `
  --output_path ./sparse_test

# 4. Convert to text
mkdir sparse_test/0_txt -Force
& $colmap model_converter `
  --input_path ./sparse_test/0 `
  --output_path ./sparse_test/0_txt `
  --output_type TXT
```

- Loop detection is left out because it needs a vocabulary tree file.
- In cmd, use `^` for line continuation and `set colmap=...` / `%colmap%`.
- If you get a missing-DLL error, run `COLMAP.bat` from the folder one level up.

---

## 8. The actual cause: 60 fps, every frame extracted

**User:** The video is 60fps btw. *… Yes I did extract every frame.*

**Claude:**

That's very likely the cause. With every frame extracted, `overlap 15` only links frames a quarter of a second apart. You barely move in that time, so there's almost no parallax, depths come out unstable and too large (the "far-away cloud"), and small rotation errors pile up.

**Fix: extract ~3 fps** (one frame every ~20) and rerun with a fresh database:

```powershell
$colmap = "C:\Users\Eugene\Downloads\colmap-x64-windows-cuda\bin\colmap.exe"

# 0. Extract 3 frames per second
mkdir images -Force
ffmpeg -i video.mp4 -vf fps=3 -qscale:v 2 images/%05d.jpg

# 1. Feature extraction
& $colmap feature_extractor `
  --database_path ./test.db `
  --image_path ./images `
  --ImageReader.single_camera 1 `
  --ImageReader.camera_model OPENCV `
  --ImageReader.camera_params "1400,1400,540,960,0,0,0,0" `
  --SiftExtraction.estimate_affine_shape 1 `
  --SiftExtraction.domain_size_pooling 1

# 2. Matching
& $colmap sequential_matcher `
  --database_path ./test.db `
  --SequentialMatching.overlap 15 `
  --SequentialMatching.quadratic_overlap 1 `
  --FeatureMatching.guided_matching 1

# 3. Mapping
mkdir sparse -Force
& $colmap mapper `
  --database_path ./test.db `
  --image_path ./images `
  --output_path ./sparse

# 4. Convert to text
mkdir sparse/0_txt -Force
& $colmap model_converter `
  --input_path ./sparse/0 `
  --output_path ./sparse/0_txt `
  --output_type TXT
```

Focal-length refinement is left on this run; fx should stay roughly 1300–1600. If it drifts far outside, rerun the mapper with the three `--Mapper.ba_refine_* 0` flags. If affine/DSP extraction is too slow, remove those two lines.

**User:** Re-ran the extraction with 5 fps.

**Claude:** 5 fps works well for a room walk. `overlap 15` now spans 3 seconds; `--SequentialMatching.overlap 20` adds a bit more connectivity. Make sure to use a new `test.db`. Afterwards check for `sparse/1`, the fx in `cameras.txt`, and whether cameras point toward different walls.

**User:** Oh yeah looks much better now.

**Claude:** Next steps for a Gaussian splat:
1. Check fx in `cameras.txt` (1300–1600 range).
2. Undistort for the splat trainer:
   ```powershell
   & $colmap image_undistorter `
     --image_path ./images `
     --input_path ./sparse/0 `
     --output_path ./undistorted `
     --output_type COLMAP
   ```
   Some trainers (gsplat, Brush) want `undistorted/sparse` renamed to `sparse/0`.
3. If parts don't line up, turn on loop detection in the matcher.

---

## 9. The mapper "discards" the reconstruction

**User:** It was reconstructing quite well and then it discarded the reconstruction and started from scratch a few times and gave up.

**Claude:**

It probably didn't throw anything away. When COLMAP can't register more frames to the current model, it closes that model and starts a new one; the GUI then switches to the new model. Check `sparse/` for `0`, `1`, `2`…, or the GUI's model dropdown. "Gave up" means the leftover frames couldn't form a usable model; finished models are kept (only very small ones, under 10 images, are dropped).

**Why it splits:** a stretch of the walk where frames stop linking: a quick turn with motion blur, a blank wall, a window, a mirror.

**Ways to get one model:**
1. **Exhaustive matching** (no need to re-extract):
   ```powershell
   & $colmap exhaustive_matcher --database_path ./test.db --FeatureMatching.guided_matching 1
   ```
2. **Make the mapper accept harder frames:**
   ```powershell
   --Mapper.abs_pose_min_num_inliers 15 `
   --Mapper.abs_pose_min_inlier_ratio 0.15 `
   --Mapper.min_num_matches 10
   ```
   (defaults 30, 0.25, 15)
3. **Add more frames at the weak spot** (10–15 fps for that section), or remove very blurry ones.
4. **Try `colmap global_mapper`.**

---

## 10. Merging models

**User:** Is there a way to merge the models?

**Claude:** Yes, with `model_merger`, but it needs images shared between the models:

```powershell
mkdir sparse/merged -Force
& $colmap model_merger `
  --input_path1 ./sparse/0 `
  --input_path2 ./sparse/1 `
  --output_path ./sparse/merged

& $colmap bundle_adjuster `
  --input_path ./sparse/merged `
  --output_path ./sparse/merged
```

**If it fails ("Failed to merge")**, the models share no frames:
1. **Register the other frames into `sparse/0`:**
   ```powershell
   mkdir sparse/reg -Force
   & $colmap image_registrator `
     --database_path ./test.db `
     --input_path ./sparse/0 `
     --output_path ./sparse/reg `
     --Mapper.abs_pose_min_num_inliers 15 `
     --Mapper.abs_pose_min_inlier_ratio 0.15

   & $colmap bundle_adjuster --input_path ./sparse/reg --output_path ./sparse/reg
   ```
   Only works if matches exist across the gap.
2. **Re-match with `exhaustive_matcher` and rerun the mapper.** Usually cleaner.

**User:** I ran matching in the GUI.

**Claude:** Fine: GUI and CLI share the same database. If you also reconstructed in the GUI, use **File → Export all models** to write `0`, `1`… folders. Merging and registration are command-line only. To re-match exhaustively in the GUI: **Processing → Feature matching → Exhaustive**, guided matching on, Run; then start a fresh reconstruction from an empty model set. If it was already exhaustive and still split, add more frames from the weak stretch.

---

## 11. Parameters for 2160p

**User:** What are the params for a 2160p image?

**Claude:** For portrait 4K (2160×3840):

```
--ImageReader.camera_model OPENCV
--ImageReader.camera_params "2800,2800,1080,1920,0,0,0,0"
--SiftExtraction.max_image_size 3840
```

- **Focal length:** 2800 with stabilisation on; ~2580 with it off. Best: double the fx your 1080p reconstruction settled on, if both clips used the same mode.
- **Principal point:** 1080, 1920 (landscape: 1920, 1080).
- **`max_image_size`:** default 3200 downsamples harmlessly; 3840 uses full detail but needs more time and GPU memory.

Everything else stays the same.

---

## 12. What dense reconstruction does

**User:** What does "dense reconstruction" do?

**Claude:** Multi-view stereo (MVS) on top of the sparse model, estimating depth for almost every pixel:

1. **`image_undistorter`**: removes distortion, sets up the workspace.
2. **`patch_match_stereo`** (CUDA): for each image and pixel, searches for the depth and normal that best match neighbouring views using PatchMatch. With `geom_consistency`, a second pass checks agreement between depth maps.
3. **`stereo_fusion`**: merges depth maps into one point cloud, keeping points enough views agree on.
4. **Meshing (optional)**: `poisson_mesher` or `delaunay_mesher`.

**For Gaussian splatting you don't need it**: the trainer uses poses and sparse points. Dense is useful for actual geometry (a mesh for measuring, printing or Blender; a point cloud for CAD/BIM) or a denser splat starting point. At 4K, `--max_image_size 2000` on the undistorter keeps it manageable.

**User:** How do I do it in the UI?

**Claude:**
1. Load/import the sparse model and select it in the model dropdown.
2. **Reconstruction → Dense reconstruction**.
3. **Select** an empty workspace folder (e.g. `./dense`).
4. **Options** first: undistortion max image size ~2000 for 4K; geometric consistency on in stereo.
5. Run in order: **Undistortion → Stereo** (slow, GPU) **→ Fusion** (`dense/fused.ply`) **→ Poisson / Delaunay** (optional).

Stereo saves each depth map as it finishes; rerunning skips completed images. Inspect results in MeshLab, CloudCompare or Blender.

---

## 13. Markers on walls

**User:** Would it help if I placed markers on walls? QR codes or smth?

**Claude:** Yes, if the model splits at blank walls. But COLMAP treats markers as texture, not as markers.

- **QR codes aren't ideal:** identical corner squares and similar grids produce near-identical SIFT features and wrong matches.
- **Better:** random, non-repeating texture (noise or speckle prints, magazine pages, posters), or **ArUco/AprilTags with different IDs**. A few A4 sheets per wall is plenty at 4K; matte paper.
- **Uses:** bridging gaps, and real-world scale (measure between two markers).
- **For a clean splat:** film with markers, reconstruct; remove markers and film again; register the clean frames into the marked model with `image_registrator`; train only on clean frames.
- **Try first:** 4K, keep furniture/edges in frame, turn slowly, lock exposure.

**User:** Can you generate about 10 pages of ArUco tags as a PDF, 6 per page?

**Claude:** Generated `aruco_6x6_tags_A4.pdf` (sent as a separate file): 10 A4 pages, 6 tags each, IDs 0–59 from `DICT_6X6_250`, 70 mm tags, verified with OpenCV's detector.
- Print at 100% / actual size and check the 100 mm scale bar on each page.
- Cut along the dashed lines, keeping the white border.
- Use each ID once, spread over blank walls; matte paper.
- Detect with `DICT_6X6_250` in OpenCV.

---

## 14. Photometric vs geometric, partial dense reconstruction

**User:** What is photometric and geometric, and why can't I do a partial dense reconstruction with just half of the images?

**Claude:**

- **Photometric:** PatchMatch finds the depth/normal whose surrounding patch looks most similar (NCC) in neighbouring views. Appearance only: good coverage but noisy in textureless areas, reflections and occlusions.
- **Geometric:** a second pass that adds a consistency check: does the neighbouring view's depth map agree when projecting there and back? Much cleaner, somewhat fewer pixels. Normally the one to fuse.

Both are saved in `stereo/depth_maps/` (`*.photometric.bin`, `*.geometric.bin`); fusion's input type chooses which.

**Why half doesn't simply work:** the workspace covers all registered images, each image's ~20 source views can be anywhere in the full set, and the geometric pass needs those neighbours' photometric depth maps. The GUI also has no image selection.

**Workaround: make a smaller sparse model first:**
```powershell
Get-ChildItem ./images | Sort-Object Name | Select-Object -Skip 300 |
  ForEach-Object { $_.Name } | Set-Content delete.txt

mkdir sparse_half -Force
& $colmap image_deleter `
  --input_path ./sparse/0 `
  --output_path ./sparse_half `
  --image_names_path ./delete.txt
```
Then run dense on `sparse_half`. Poses are unchanged, so it lines up with the full model. For a region of space instead, use `colmap model_cropper`.

---

## 15. Fusion, Poisson and Delaunay buttons

**User:** What do the fusion, Poisson and Delaunay buttons do?

**Claude:**

**Fusion:** turns depth maps into one point cloud. Observations of the same spot that agree (within ~2 px reprojection, ~1% depth, ~10° normal) are averaged into one point; at least 5 images must agree (`min_num_pixels`). Outputs `fused.ply` and `fused.ply.vis` (which images saw each point).

**Poisson** (screened Poisson surface reconstruction): treats points and normals as samples of an inside/outside function's gradient, solves on an octree, extracts the surface. No visibility used. Smooth, watertight, fills small holes, but invents surface where there's no data (seals doorways, windows). Trim removes weakly supported parts; octree depth sets resolution.

**Delaunay:** tetrahedralises the points, uses camera-to-point lines of sight from `.vis` to mark empty space, graph-cuts tetrahedra into inside/outside. Respects what cameras saw: thin structures and sharp edges survive; unobserved areas stay holes. Rougher. Can run on the sparse model too.

For a room, Delaunay is usually more faithful. Both produce vertex-coloured meshes; for textures use OpenMVS (`TextureMesh`) or MeshLab.

---

## 16. Animating Gaussian splats

**User:** Can a Gaussian splat (generated in LichtFeld for example) be animated?

**Claude:** Yes. Four kinds, varying in difficulty:

1. **Camera animation (easy):** fly-throughs and orbits. SuperSplat's timeline keyframes the camera, renders to video, and can import COLMAP `images.txt` as keyframes. LichtFeld exports PLY/SPZ (and drag-and-drop into Blender since v0.5.4.1) for animating elsewhere.
2. **Moving parts as solid objects:** select a group of Gaussians, separate it, keyframe it in Blender/Unity/Unreal/PlayCanvas. Catches: lighting is baked in, and what's underneath was never captured.
3. **Bending and rigging:** KIRI's free 3DGS Render 5.0 Blender add-on transfers deformation from a rigged proxy mesh to the splat (experimental). Houdini 22 supports Bone Deform, Surface Deform and other SOPs on splat data natively. Limits: stretched Gaussians blur, view-dependent colour must rotate with each Gaussian, lighting stays baked.
4. **Real motion (4D splats):** needs synchronised multi-camera video, trained per frame or as a time-varying model. SuperSplat plays numbered PLY sequences.

Plus decorative shader effects (assemble, dissolve, waves).

---

## 17. 4D: per-frame training vs alternatives

**User:** For 4D do I need to retrain a full model on every frame?

**Claude:** No.

1. **Train every frame independently:** fully flexible but expensive, large, and it flickers.
2. **Warm-start each frame from the previous one:** short optimisation (sometimes only position/rotation). Dynamic 3D Gaussians (Luiten et al.), 3DGStream. Fast, less flicker, free tracking; struggles with new content and fast motion.
3. **One model for the whole sequence:** canonical Gaussians + deformation field (4D-GS by Wu et al., Deformable 3DGS); true 4D Gaussians sliced in time; Spacetime Gaussians (polynomial paths, fading opacity). Compact and smooth; big or sudden changes are hard; needs a compatible renderer (or export per-frame PLYs).

**Shortcut:** train the static background once and model only the moving part over time. All need synchronised multi-camera capture; single-video methods (Shape of Motion, MoSca) exist but are noticeably lower quality.

**User:** Is there software that lets me train the second method?

**Claude:** No polished click-through app as far as I can find.

- **Research code:** Dynamic 3D Gaussians (`JonathonLuiten/Dynamic3DGaussians`); 3DGStream (CVPR 2024). A 2026 CVPR workshop paper argues a plain warm start (initialise at the first frame and propagate, no densification) is competitive with per-frame training for synchronised multi-camera footage.
- **DIY loop:** calibrate the rig once (COLMAP on frame 0, reuse poses); train frame 0 fully; for each next frame load the previous Gaussians and train 1–3k iterations with densification off (optionally freeze colour, opacity, scale); export numbered PLYs.
- **gsplat** suits this best (per-attribute freezing in a few lines). LichtFeld has Python scripting and init-from-file, but I couldn't confirm it accepts a trained splat as the starting point.
- Capture: several synchronised fixed cameras; phones work if synced (clap/flash) with locked focus and exposure.

**User:** And the third method?

**Claude:** Research code only, Linux or WSL2 with Python/conda:

- **4DGaussians** (hustvl, CVPR 2024): deformation field. Easiest for own footage: one folder per camera (`cam01`, `cam02`, …) with numbered frames. Old dependency stack (Python 3.7, older PyTorch).
- **SpacetimeGaussians** (OPPO, CVPR 2024): polynomial motion + temporal opacity, very fast rendering (lite version 8K at 60 FPS on an RTX 4090), splaTV web viewer. On Windows, via WSL2.
- **4C4D** (CVPR 2026): native 4D Gaussians for extremely sparse setups (4 cameras), MASt3R for the starting cloud.

Notes: GPU memory is the limit (on an 8 GB RTX 4060, reduce resolution or clip length); evaluate the trained model per time step to export PLY sequences; calibration as before.

---

## 18. Exporting dense results for LichtFeld

**User:** In COLMAP how do I export a dense reconstruction for LichtFeld to use?

**Claude:**

**1. Use the dense workspace as the dataset:**
```
dense/
├── images/       ← undistorted frames
├── sparse/       ← cameras.bin, images.bin, points3D.bin (PINHOLE cameras)
├── stereo/
└── fused.ply
```
Load `dense` in LichtFeld as a COLMAP dataset. If it complains about the layout, move the `.bin` files into `dense/sparse/0/`.

**2. Use `fused.ply` as the starting cloud**, either:
- **(a)** LichtFeld's initialisation-file option (it accepts meshes such as obj, fbx, gltf…; check whether it takes a PLY point cloud), or
- **(b)** replace `points3D.bin` (run from `dense`, `pip install numpy plyfile`):
  ```python
  import numpy as np, struct
  from plyfile import PlyData

  v = PlyData.read("fused.ply")["vertex"]
  xyz = np.stack([v["x"], v["y"], v["z"]], 1)
  rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8)

  MAX = 2_000_000                      # downsample, splat init doesn't need more
  if len(xyz) > MAX:
      idx = np.random.default_rng(0).choice(len(xyz), MAX, replace=False)
      xyz, rgb = xyz[idx], rgb[idx]

  import shutil; shutil.copy("sparse/points3D.bin", "sparse/points3D_sparse_backup.bin")
  with open("sparse/points3D.bin", "wb") as f:
      f.write(struct.pack("<Q", len(xyz)))
      for i, (p, c) in enumerate(zip(xyz, rgb), 1):
          f.write(struct.pack("<Q3d3BdQ", i, *map(float, p), *c, 0.0, 0))  # id, xyz, rgb, error, track_len=0
  print(len(xyz), "points written")
  ```
  Points get empty observation lists; COLMAP itself may complain afterwards, hence the backup.

**Worth it?** Helps mostly on blank walls; elsewhere densification fills in anyway, and a benchmark found dense initialisation can sometimes degrade results. Compare a sparse-init and a dense-init run.

---

## 19. Pruning floating points

**User:** Is it possible to automatically prune points that are just floating disconnected from everything with either COLMAP or LichtFeld?

**Claude:** No dedicated isolation filter in either, as far as I can find.

**COLMAP's quality filters:**
- Sparse:
  ```powershell
  & $colmap point_filtering `
    --input_path ./sparse/0 --output_path ./sparse/0_filtered `
    --min_track_len 3 --max_reproj_error 2 --min_tri_angle 2
  ```
- Dense fusion: raise `StereoFusion.min_num_pixels` (5 → 8–10), lower `max_reproj_error` and `max_depth_error`.
- `model_cropper` to a bounding box.

**Isolation-based (statistical outlier removal):**
- CloudCompare: Tools → Clean → SOR filter.
- Open3D, in the conversion script after loading:
  ```python
  import open3d as o3d   # pip install open3d
  pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
  _, keep = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
  xyz, rgb = xyz[keep], rgb[keep]
  ```

**Splat floaters (LichtFeld):** train inside a crop box (since v0.5.4.1, far fewer floaters); delete leftovers manually; or filter the exported PLY:
```python
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

ply = PlyData.read("splat.ply"); v = ply["vertex"].data
xyz = np.stack([v["x"], v["y"], v["z"]], 1)
d, _ = cKDTree(xyz).query(xyz, k=21)          # 20 neighbours + self
md = d[:, 1:].mean(1)
opacity = 1 / (1 + np.exp(-v["opacity"]))      # stored as logit
keep = (md < md.mean() + 2.0 * md.std()) & (opacity > 0.05)
PlyData([PlyElement.describe(v[keep], "vertex")]).write("splat_clean.ply")
print(f"kept {keep.sum()} / {len(keep)}")
```
Semi-transparent haze is a different problem; crop box and better capture coverage help more there.

---

## 20. Getting points on the whole wall, not just the markers

**User:** And then with markers how do I get the whole wall to produce points rather than just the markers?

**Claude:** Markers fix tracking, not depth between them: on a blank wall every patch looks alike.

1. **Bigger PatchMatch patches:**
   ```powershell
   --PatchMatchStereo.window_radius 9          # default 5
   --PatchMatchStereo.max_image_size 2000      # lower resolution = effectively larger window
   --PatchMatchStereo.filter_min_ncc 0.05      # default 0.1; accept weaker matches
   --PatchMatchStereo.num_iterations 7
   ```
2. **Fill from a mesh** (Poisson stretches a surface between markers, edges and corners):
   ```python
   import open3d as o3d, numpy as np
   mesh = o3d.io.read_triangle_mesh("dense/meshed-poisson.ply")
   filled = mesh.sample_points_poisson_disk(1_000_000)          # keeps vertex colours
   dense = o3d.io.read_point_cloud("dense/fused.ply")
   merged = dense + filled
   o3d.io.write_point_cloud("dense/fused_filled.ply", merged)
   ```
   Trim Poisson blobs first. Or fit a plane per wall (Open3D `segment_plane`) and fill it.
3. **Learned depth** (MASt3R, VGGT, Depth Anything) gives continuous depth on blank walls; convert to points with your COLMAP poses.
4. **Depth supervision during splat training** (gsplat, Inria depth regularisation) keeps walls flat instead of hazy.

Also possible: project a random pattern for a geometry-only pass, then film clean for colour. Recommendation: plane fill + depth supervision.

---

## 21. Two phones on a 3D-printed rig

**User:** Would it be helpful to do a video from two phones connected with a 3D printed rig?

**Claude:** A bit, but it doesn't fix blank walls (a stereo pair needs texture too), and for a static scene one walking phone already gives any parallax you want.

**What it adds:**
1. **Coverage** if angled apart (e.g. one level, one tilted 30–45° up): walls plus ceiling in one walk, and links that keep the model connected through blank stretches.
2. **Scale and stability with the rig constraint** (COLMAP 3.12+ rig support, as far as I know), but frames must be synced: clap at the start, 60 fps (≤ ~8 ms offset); check sync holds at the end because of variable frame rate.

**Without the rig constraint, no sync needed:** put frames in `images/phoneA` and `images/phoneB`, run `feature_extractor` once per phone with `--ImageReader.image_list_path` and its own `camera_params`, then match together.

For 4D, a rigid rig is the wrong shape; cameras should surround the subject (4+).

---

## 22. A Jupyter or marimo pipeline

**User:** Can a pipeline for all of this be set up in Jupyter or marimo?

**Claude:** Yes.

**Running COLMAP from Python:** pycolmap (`extract_features`, `match_exhaustive`, `incremental_mapping`, `undistort_images`, `patch_match_stereo`, `stereo_fusion`). Plain `pip install pycolmap` has no CUDA; GPU wheels (`pycolmap-cuda12`) are Linux-only for now.
- **Windows PC:** call the CUDA `colmap.exe` for heavy steps; use CPU pycolmap for reading and checking models.
- **Linux laptop:** `pip install pycolmap-cuda12`, everything in pycolmap.

```python
import subprocess, pathlib
COLMAP = r"C:\Users\Eugene\Downloads\colmap-x64-windows-cuda\bin\colmap.exe"

def colmap(cmd, out=None, **opts):
    if out and pathlib.Path(out).exists():          # skip finished steps
        print(f"skip {cmd}: {out} exists"); return
    args = [COLMAP, cmd] + [f"--{k.replace('__', '.')}={v}" for k, v in opts.items()]
    subprocess.run(args, check=True)

colmap("feature_extractor", database_path="test.db", image_path="images",
       ImageReader__single_camera=1, ImageReader__camera_model="OPENCV",
       ImageReader__camera_params="2800,2800,1080,1920,0,0,0,0")
```

**Stages:** config → ffmpeg extraction → features/matching/mapping → checks (models, registered frames, fx) → undistort/stereo/fusion → cleanup (SOR, wall-plane fill) → export for LichtFeld → training → splat cleanup.

**Jupyter vs marimo:** marimo is reactive (great for quick parameter tweaks, dangerous for slow steps; gate those behind `mo.ui.run_button()` and skip finished outputs). Notebooks are plain `.py` files. Jupyter gives manual control. Recommendation: marimo with run buttons.

**User:** Including viewing btw.

**Claude:** Build it around **viser** (nerfstudio's 3D viewer), embedded as an iframe:

| Stage | What to look at |
|---|---|
| Sparse model | Camera frustums along the path, coloured by model, plus sparse points |
| Dense | `fused.ply` before/after outlier removal |
| Meshes | Poisson or Delaunay, with filled wall planes as overlay |
| Splat | The trained PLY rendered as Gaussians (native splat rendering) |

Plus 2D views: a strip of frames marking which registered, depth maps next to photos, and slider-driven previews for quick steps.

---

## 23. LichtFeld vs a native Python trainer

**User:** Would a different native Python tool other than LichtFeld work better or the same?

**Claude:** For a plain static scene, about the same quality; the difference is control inside a notebook.

**LichtFeld:** has a command line (e.g. `-d data/garden -o output/garden --strategy mcmc --max-cap 500000`), fast C++/CUDA, Windows binaries; but a black box beyond its command-line options.

**gsplat:** training is a PyTorch loop you can change:
- monocular depth loss for blank walls (its example trainer's `depth_loss` uses sparse COLMAP depths; adding Depth Anything/MASt3R targets is a few lines);
- the warm-start 4D loop (freezing attributes, densification off);
- custom floater pruning during training;
- live viser viewing while training.

Downsides: Windows install means compiling CUDA (simple `pip install` on Linux); somewhat slower. Workable on 8 GB with memory-saving mode and reduced resolution.

**Recommendation:** for one notebook covering everything including 4D experiments, use gsplat on the Linux laptop (where pycolmap CUDA works too). Windows only: LichtFeld via command line for standard training, gsplat once you need custom losses. Other Python options (splatfacto, original Inria code) are built on gsplat or older and slower.
