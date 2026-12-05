"""Undistort and Train Splats (BLENDER_PLAN.md §7 Rasters & masks, Splats).

Ref: notebooks/01_video_to_sparse.py (undistort cell), notebooks/03_train_gsplat.py.
"""

from __future__ import annotations

from pathlib import Path

import bpy

from ..core import splats as splat_files
from ..engine import NodeError
from ..sockets import legacy_socket
from .base import SplattingNode, fold, on_change

legacy_socket("int", owner="train_splats_test_every")  # removed parameter: registered so saved values migrate

_THREADS = dict(name="Threads", default=0, min=0, max=256,
                description="0 = the preferences' default (automatic). Never changes the result")


class SplattingUndistortNode(SplattingNode, bpy.types.Node):
    """Resample the frames to pinhole cameras without lens distortion (COLMAP's image undistorter), as gsplat and
    COLMAP's dense stereo need: Views out. The model's cameras are scaled to the linked frames' size first. Frames
    not kept by Filter Cameras are left out"""

    bl_idname = "SplattingUndistortNode"
    bl_label = "Undistort"
    bl_icon = "IMAGE_PLANE"

    node_type = "undistort"
    node_version = 2  # 2: Views output
    inputs_def = (("frames", "Frames", "frames", False), ("cameras", "Cameras", "cameras", False))
    input_tips = {"frames": "Raw frames of the model's captures, any size (the ones the model was made from, or "
                            "Resize Frames of them); matched to the model's frames by capture and file name",
                  "cameras": "The model's Cameras (any mapper or model-editing node; Filter Cameras for a subset)"}
    outputs_def = (("views", "Views", "views"),)
    output_tips = {"views": "The undistorted frames with their pinhole cameras (same poses and coordinates)"}
    required_inputs = ("frames", "cameras")
    perf_props = (("threads", "threads"),)

    threads: bpy.props.IntProperty(**_THREADS)


class SplattingTrainSplatsNode(SplattingNode, bpy.types.Node):
    """Train Gaussian splats with gsplat on the GPU: MCMC densification, only the Gaussians a frame sees are
    updated (SelectiveAdam). Frames marked in Held Out are never trained on and measure PSNR. Starts from the Points,
    or continues from linked Splats"""

    bl_idname = "SplattingTrainSplatsNode"
    bl_label = "Train Splats"
    bl_icon = "SHADING_RENDERED"

    node_type = "train_splats"
    node_version = 3  # 3: continue from Splats (fine-tune); 2: held-out frames from a Selection
    gpu = True
    inputs_def = (("views", "Views", "views", False), ("points", "Points", "points", False),
                  ("splats", "Splats", "splats", False), ("held_out", "Held Out", "array", False))
    array_inputs = {"held_out": "views"}
    input_tips = {"views": "Undistorted Views (Undistort, then Resize Frames for a smaller training size): trained "
                           "at their own size",
                  "points": "Starting points in the same coordinates (Filter Points' kept points only). Either "
                            "Points or Splats",
                  "splats": "Optional: continue from these splats instead of Points (e.g. Train → Filter Splats → "
                            "Train): every Gaussian kept as it is, all SH bands from the first step, positions at a "
                            "small constant learning rate",
                  "held_out": "Optional: frames never trained on, which measure the held-out PSNR (true/false per "
                              "frame of these Views), e.g. Index → Math Modulo 8 → Compare = 0. A Boolean false = none. "
                              "Unlinked: none"}
    params_def = (
        ("steps", "Steps", "int",
         dict(default=7000, min=100, soft_max=30000, step=1000,
              description="Training steps (one frame each). 7000 previews well; 30 000 is gsplat's full run")),
        ("max_gaussians", "Max Gaussians (M)", "float",
         dict(default=1.0, min=0.01, soft_max=6.0, precision=2,
              description="MCMC's cap, in millions: Gaussians grow to this many. ≈ 0.7 KB of GPU memory each")),
        ("sh_degree", "SH Degree", "int",
         dict(default=3, min=0, max=3, description="View-dependent colour: spherical harmonics bands (one more "
                                                   "every 1000 steps up to this)")),
        ("init_scale", "Start Size", "float",
         dict(default=1.0, min=0.01, soft_max=2.0, precision=2,
              description="Starting Gaussian size as a share of the distance to the nearest points (1.0 for "
                          "dense or SfM points; gsplat's MCMC preset of 0.1 leaves a dense start nearly black)")),
    )
    outputs_def = (("splats", "Splats", "splats"),)
    output_tips = {"splats": "The trained Gaussians (splats.ply in the bake, standard 3DGS PLY)"}
    required_inputs = ("views",)
    hashed_props = ("antialiased",)
    perf_props = (("update_every", None), ("loader_threads", None))

    antialiased: bpy.props.BoolProperty(
        name="Anti-aliased", default=False, update=on_change,
        description="gsplat's anti-aliased rasterisation (Mip-Splatting's 2D filter): fewer artefacts when "
                    "viewed from farther away or at another resolution")
    update_every: bpy.props.IntProperty(
        name="Update Every", default=500, min=0, soft_max=5000, step=100,
        description="While training, show the splats in linked Viewers every this many steps (0 = only the "
                    "result). Never changes the result. Large splat counts take a moment to show")
    loader_threads: bpy.props.IntProperty(name="Loader Threads", default=4, min=1, max=32,
                                          description="Threads reading frames ahead. Never changes the result")

    def sync_sockets(self):
        # Saved with a Hold Out Every socket: the same frames as Index → Math Modulo → Compare = 0 nodes.
        old = next((s for s in self.inputs if s.identifier == "test_every"), None)
        if old is not None:
            every = getattr(old, "default_value", None)  # its socket class is gone: read the stored property
            if every is None:
                try:
                    every = old["default_value"]
                except (KeyError, TypeError):
                    every = 8
            every = int(every)
            self.inputs.remove(old)
            self.add_missing_inputs()
            views = next((s for s in self.inputs if s.identifier == "views"), None)
            held = next((s for s in self.inputs if s.identifier == "held_out"), None)
            if every > 0 and views is not None and views.links and held is not None and not held.links:
                from .points import add_every_nth

                out = add_every_nth(self.id_data, views.links[0].from_socket, every, per_capture=False,
                                    location=(self.location.x, self.location.y - 300))
                self.id_data.links.new(out, held)
        super().sync_sockets()

    def convert_inputs(self, inputs):
        if not inputs.get("points") and not inputs.get("splats"):
            raise NodeError("connect Points (a fresh start) or Splats (continue training)")
        v = inputs["views"]
        if v.get("ready") and (v.get("space") or {}).get("kind") != "undistorted":
            raise NodeError("gsplat needs pinhole frames: link Undistort's Views")
        sel = inputs.get("held_out")
        if sel and sel.get("ready", True) and v.get("ready"):
            if sel.get("domain") not in (v.get("hash"), *v.get("aliases", [])):
                raise NodeError("Held Out must be an Array on these Views (e.g. Index of the Views → Modulo → Compare)")
            if sel.get("dtype") != "bool":
                raise NodeError("Held Out must be yes/no: turn it into one with Compare")
            if "values" in sel and all(v.all() for v in sel["values"]):
                raise NodeError("Held Out marks every frame: nothing left to train on")
        return inputs

    def live_output(self, sid: str, r) -> dict | None:
        """While the bake runs: the worker's latest snapshot (Update Every) as a Splats handle for the Viewer."""
        out_dir = getattr(r.job, "out_dir", None) if r.job else None
        f = Path(out_dir) / "live_splats.ply" if out_dir and sid == "splats" else None
        if f is None or not f.is_file():
            return None
        try:
            mtime = f.stat().st_mtime_ns
            n = splat_files.count(f)
        except (OSError, ValueError):
            return None
        return dict(type="splats", file=f.name, bake_dir=str(out_dir), ready=True, live=True, n=n,
                    hash=f"live-{r.hash}-{mtime}", coords=((r.inputs or {}).get("views") or {}).get("coords"))

    def draw_settings(self, context, layout):
        layout.prop(self, "antialiased")
        layout.prop(self, "update_every")

    def draw_perf(self, context, layout):
        body = fold(layout, self, "show_perf")
        if body is not None:
            body.prop(self, "loader_threads")


CLASSES = [SplattingUndistortNode, SplattingTrainSplatsNode]
