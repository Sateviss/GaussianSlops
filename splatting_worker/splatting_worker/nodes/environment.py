"""Environment from Splats (BLENDER_PLAN.md §7 Splats): a 360° panorama of the splats seen from one point, as
lighting for meshes placed in the scene.

gsplat renders six 90° pinhole views (a cube) at the point; every panorama pixel samples the cube face its
direction falls on. The panorama uses Blender's equirectangular layout (Environment Texture, default mapping) in
Blender world axes, so it lines up with the splats as the Viewer shows them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..runtime import Job, JobError, node
from .sfm import points_keep

# Cube faces in Blender world axes: (forward, up). Right = forward × up.
FACES = (((1, 0, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)),
         ((0, 0, 1), (0, -1, 0)), ((0, 0, -1), (0, 1, 0)))
MARGIN = 0.02  # faces see slightly past 90°, so bilinear sampling at a face's edge stays inside it


def face_rotations() -> np.ndarray:
    """(6, 3, 3): world direction → OpenCV camera axes (x right, y down, z forward) per face."""
    out = []
    for f, u in FACES:
        f, u = np.array(f, np.float64), np.array(u, np.float64)
        out.append(np.stack([np.cross(f, u), -u, f]))
    return np.array(out)


def equirect_directions(width: int, height: int) -> np.ndarray:
    """(H, W, 3) unit directions, Blender world axes, rows top to bottom. Blender's equirectangular mapping
    (Cycles `direction_to_equirectangular`): u = 0.5 − atan2(y, x) / 2π, v = 0.5 + asin(z) / π, v = 1 at the
    image's top row, so the centre column looks along +X and +Y is left of it."""
    u = (np.arange(width) + 0.5) / width
    v = 1.0 - (np.arange(height) + 0.5) / height
    phi = (0.5 - u) * 2 * np.pi
    lat = (v - 0.5) * np.pi
    cl = np.cos(lat)[:, None]
    return np.stack([cl * np.cos(phi)[None], cl * np.sin(phi)[None], np.broadcast_to(np.sin(lat)[:, None],
                                                                                    (height, width))], -1)


def face_intrinsics(size: int) -> np.ndarray:
    f = (size / 2) / (1 + MARGIN)
    return np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], np.float32)


def cube_to_equirect(faces: np.ndarray, width: int, height: int) -> np.ndarray:
    """faces (6, S, S, C) rendered with `face_rotations` and `face_intrinsics(S)` → (H, W, C) panorama."""
    import cv2

    size = faces.shape[1]
    K = face_intrinsics(size)
    d = equirect_directions(width, height)
    cam = np.einsum("kij,hwj->khwi", face_rotations(), d)  # (6, H, W, 3)
    which = np.argmax(cam[..., 2], 0)  # the face each direction points into most
    out = np.zeros((height, width, faces.shape[3]), np.float32)
    for k in range(6):
        sel = which == k
        c = cam[k][sel]
        x = (K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2] - 0.5).astype(np.float32)  # pixel centres at integers
        y = (K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2] - 0.5).astype(np.float32)
        # remap wants maps under 32 767 pixels a side: lay the selected pixels out as rows of 4096
        m = len(c)
        pad = -m % 4096
        x, y = np.pad(x, (0, pad)).reshape(-1, 4096), np.pad(y, (0, pad)).reshape(-1, 4096)
        s = cv2.remap(np.ascontiguousarray(faces[k], np.float32), x, y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
        out[sel] = s.reshape(-1, faces.shape[3])[:m]
    return out


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def boost_highlights(srgb: np.ndarray, linear: np.ndarray, boost: float, start: float = 0.85) -> np.ndarray:
    """Near-white pixels (brightest channel ≥ `start` in sRGB) scaled up towards `boost` ×, smoothly: the photos
    clipped lamps and windows at white, so their light is otherwise far too weak."""
    if boost <= 1.0:
        return linear
    t = np.clip((srgb.max(-1, keepdims=True) - start) / (1.0 - start), 0.0, 1.0)
    return linear * (1.0 + (boost - 1.0) * t * t * (3 - 2 * t))


def read_splats(path: Path) -> dict[str, np.ndarray]:
    """A standard 3DGS PLY (gsplat's `export_splats`) as gsplat's raw parameters: means, log scales, quaternions
    (w x y z), logit opacities, SH (N, K + 1, 3)."""
    with open(path, "rb") as f:
        head = b""
        while b"end_header\n" not in head:
            chunk = f.read(4096)
            if not chunk:
                raise JobError(f"{path}: no PLY header")
            head += chunk
    text = head.split(b"end_header\n")[0]
    offset = len(text) + len(b"end_header\n")
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}
    n, props = 0, []
    for line in text.decode("ascii", "replace").splitlines():
        w = line.split()
        if w[:2] == ["element", "vertex"]:
            n = int(w[2])
        elif w[:1] == ["property"]:
            props.append((w[2], types[w[1]]))
    v = np.memmap(path, dtype=np.dtype(props), mode="r", offset=offset, shape=(n,))
    g = lambda *k: np.stack([np.asarray(v[x], np.float32) for x in k], 1)
    rest = sorted((p for p, _t in props if p.startswith("f_rest_")), key=lambda p: int(p[7:]))
    k = len(rest) // 3
    sh = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]
    if k:
        sh = np.concatenate([sh, g(*rest).reshape(n, 3, k).transpose(0, 2, 1)], 1)
    return dict(means=g("x", "y", "z"), scales=g("scale_0", "scale_1", "scale_2"),
                quats=g("rot_0", "rot_1", "rot_2", "rot_3"), opacities=np.asarray(v["opacity"], np.float32),
                sh=np.ascontiguousarray(sh))


@node("environment_from_splats")
def environment_from_splats(job: Job) -> dict:
    """Six 90° gsplat renders at the plan's centre (model coordinates), turned to Blender world axes by the plan's
    `world_to_model` rotation, joined into an equirectangular panorama (`environment.hdr`, linear)."""
    import cv2
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization

    if not torch.cuda.is_available():
        raise JobError("no CUDA GPU visible to the worker's torch")
    s, plan = job.settings, job.plan
    width = int(s.get("width", 2048))
    height = width // 2
    size = int(np.ceil(width / 4 * (1 + MARGIN))) + 2  # a face pixel per panorama pixel at the equator
    centre = np.asarray(plan["centre"], np.float64)
    A = np.asarray(plan["world_to_model"], np.float64)  # rotation: Blender world direction → model direction
    near = float(plan.get("near", 0.01))
    sp = job.input("splats")
    path = Path(sp["bake_dir"]) / sp["file"]
    t0 = time.time()
    job.progress.set(message="loading the splats", fraction=0.05)
    z = read_splats(path)
    keep = points_keep(sp)  # Filter Splats
    if keep is not None:
        z = {k: v[keep] for k, v in z.items()}
    n = len(z["means"])
    if n == 0:
        raise JobError("the Splats are empty")
    sh_degree = int(round(np.sqrt(z["sh"].shape[1]))) - 1
    t = lambda a: torch.as_tensor(a, device="cuda")
    means, quats = t(z["means"]), F.normalize(t(z["quats"]), dim=-1)
    scales, opac, sh = torch.exp(t(z["scales"])), torch.sigmoid(t(z["opacities"])), t(z["sh"])
    del z
    K = torch.as_tensor(face_intrinsics(size), device="cuda")[None].repeat(6, 1, 1)
    views = []
    for R in face_rotations():
        Rm = R @ A.T  # model direction → camera axes
        m = np.eye(4, dtype=np.float32)
        m[:3, :3], m[:3, 3] = Rm, -Rm @ centre
        views.append(m)
    job.progress.set(message=f"rendering 6 views of {size}×{size} from {n:,} Gaussians", fraction=0.3)
    with torch.no_grad():
        img, alpha, _ = rasterization(means, quats, scales, opac, sh, t(np.array(views)), K, size, size,
                                      sh_degree=sh_degree, near_plane=near, far_plane=1e10, packed=False)
    faces = img.clamp(0, 1).cpu().numpy()
    covered = float(alpha.mean())
    del means, quats, scales, opac, sh, img, alpha
    torch.cuda.empty_cache()
    job.progress.set(message="joining the views into a panorama", fraction=0.7)
    srgb = cube_to_equirect(faces, width, height)
    linear = boost_highlights(srgb, srgb_to_linear(srgb), float(s.get("highlight_boost", 1.0)))
    cv2.imwrite(str(job.out_dir / "environment.hdr"), cv2.cvtColor(linear.astype(np.float32), cv2.COLOR_RGB2BGR))
    prev = cv2.resize((np.clip(srgb, 0, 1) * 255).astype(np.uint8), (1024, 512), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(job.out_dir / "preview.jpg"), cv2.cvtColor(prev, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    seconds = time.time() - t0
    (job.out_dir / "environment.json").write_text(json.dumps(dict(centre_model=centre.tolist(), world_to_model=A.tolist(),
                                                                 near_model=near, width=width, height=height,
                                                                 face_size=size, gaussians=n)))
    info = {"panorama": f"{width}×{height} (cube faces {size}×{size})",
            "covered": f"{covered:.0%} of the view has splats (the rest is black)",
            "time": f"{seconds:.1f} s for {n:,} Gaussians"}
    handle = dict(type="environment", file="environment.hdr", width=width, height=height,
                  world_position=plan.get("world_position"))
    return dict(outputs={"environment": handle}, info=info, images=["preview.jpg"])
