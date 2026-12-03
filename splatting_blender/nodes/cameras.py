"""Camera measures (BLENDER_PLAN.md §7, Model editing): Find Lost Cameras.

Ref: notebooks/01_video_to_sparse.py §6c (lost cameras).
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from ..core import arrays
from ..core.sfm import camera_jumps, capture_groups, scene_size
from ..engine import NodeError
from .base import SplattingNode
from .points import keep_mask, points_file


def load_cameras(h: dict) -> dict:
    try:
        with np.load(Path(h.get("bake_dir") or "") / h["file"]) as z:
            return {k: z[k] for k in ("names", "C")}
    except (OSError, KeyError) as e:
        raise NodeError(f"can't read the cameras: {e}") from e


class SplattingFindLostCamerasNode(SplattingNode, bpy.types.Node):
    """Frames the mapper placed far from where they belong (the global mapper places frames that saw almost
    nothing anyway, some thousands of units away): Jump from the neighbouring frames and Points Seen, as Arrays
    on the Cameras. Compare them into a Selection of lost frames"""

    bl_idname = "SplattingFindLostCamerasNode"
    bl_label = "Find Lost Cameras"
    bl_icon = "VIEW_CAMERA"

    kind = "LIGHT"
    node_type = "find_lost_cameras"
    node_version = 1
    inputs_def = (("cameras", "Cameras", "cameras", False), ("points", "Points", "points", False))
    input_tips = {"cameras": "A mapper's Cameras",
                  "points": "Optional, for Points Seen: Points with tracks from the same model (a mapper's, or "
                            "Filter Points of them: then only the kept points count)"}
    params_def = (("window", "Neighbours", "int",
                   dict(default=10, min=1, soft_max=60,
                        description="Frames on each side of a video frame whose median centre it is compared "
                                    "with (10 = 2 s at 5 fps)")),)
    outputs_def = (("jump", "Jump", "array"), ("seen", "Points Seen", "array"))
    output_tips = {
        "jump": "Per frame, as a share of the scene size (largest side of the 1st–99th percentile box of the camera "
                "centres): video frames: distance from the median centre of their neighbouring frames; photos: "
                "distance outside that box. Large on lost frames, but also where the walk speeds up or turns: combine "
                "with Points Seen (Boolean Math), e.g. Jump > 0.1 and Points Seen < 200",
        "seen": "Per frame, how many 3D points it observes (needs Points). Frames with almost none are guesses",
    }
    required_inputs = ("cameras",)

    def compute(self, inputs, values):
        cams, pts = inputs["cameras"], inputs.get("points")
        z = load_cameras(cams)
        names, centres = z["names"], z["C"].astype(np.float64)
        groups = capture_groups(names)
        ordered = {c["id"] for c in cams.get("captures", []) if c.get("kind") == "video"}
        jump = camera_jumps(centres, groups, ordered, int(values["window"]))
        split = lambda a: [a[s:e] for _c, s, e in groups]  # noqa: E731
        group_defs = [dict(id=c) for c, _s, _e in groups]
        outs = {"jump": arrays.make(cams["hash"], group_defs, split(jump))}
        info = {"frames": f"{len(names):,} · scene size {scene_size(centres):.3g} model units",
                "jump": f"median {np.median(jump):.3f} · {int((jump > 0.1).sum())} frames > 0.1"}
        if pts:
            root = lambda x: (x.get("coords") or {}).get("root")  # noqa: E731
            if root(pts) != root(cams):
                raise NodeError("the Points come from another model than the Cameras")
            try:
                with np.load(points_file(pts)) as pz:
                    track, views = pz["track"], pz["views"]
            except (OSError, KeyError):
                raise NodeError("these Points carry no tracks: bake the mapper again to store them") from None
            keep = keep_mask(pts)
            if keep is not None:
                track = track[np.repeat(keep, views)]
            seen = np.bincount(track, minlength=len(names)).astype(np.int64)
            outs["seen"] = arrays.make(cams["hash"], group_defs, split(seen))
            info["points seen"] = f"median {np.median(seen):.0f} · {int((seen < 20).sum())} frames < 20"
        elif self.outputs["seen"].is_linked:
            raise NodeError("connect Points for Points Seen")
        return outs, info


CLASSES = [SplattingFindLostCamerasNode]
