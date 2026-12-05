"""Gaussian splat PLY files (the standard 3DGS layout gsplat's `export_splats` writes), read with numpy only.

Per vertex: x y z, f_dc_0..2 (SH degree 0), f_rest_0..(3·K − 1) (the K higher SH coefficients, channel-major:
all red, then all green, then all blue), opacity (logit), scale_0..2 (log σ), rot_0..3 (quaternion w x y z, not
normalised).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
          "char": "i1", "int8": "i1", "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
          "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4"}


def read_header(path: Path) -> tuple[int, list[tuple[str, str]], int]:
    """(vertex count, [(property, numpy dtype)], byte offset of the data). Binary little-endian vertex-only PLY."""
    with open(path, "rb") as f:
        head = b""
        while b"end_header\n" not in head:
            chunk = f.read(4096)
            if not chunk:
                raise ValueError(f"{path}: no PLY header")
            head += chunk
    text, _, _ = head.partition(b"end_header\n")
    offset = len(text) + len(b"end_header\n")
    lines = text.decode("ascii", "replace").splitlines()
    if not lines or lines[0].strip() != "ply" or not any(l.startswith("format binary_little_endian") for l in lines):
        raise ValueError(f"{path}: not a binary little-endian PLY")
    n, props, in_vertex = 0, [], False
    for line in lines:
        w = line.split()
        if w[:1] == ["element"]:
            in_vertex = w[1] == "vertex"
            if in_vertex:
                n = int(w[2])
            elif n:
                raise ValueError(f"{path}: elements after the vertices are not supported")
        elif w[:1] == ["property"] and in_vertex:
            if w[1] == "list":
                raise ValueError(f"{path}: list properties are not supported")
            props.append((w[2], _TYPES[w[1]]))
    return n, props, offset


def count(path: Path) -> int:
    return read_header(Path(path))[0]


def read(path: Path) -> dict[str, np.ndarray]:
    """position (N, 3), sh0 (N, 3), shN (N, K, 3), opacity (N,) in 0..1, scale (N, 3) σ, rotation (N, 4) w x y z
    normalised."""
    n, props, offset = read_header(Path(path))
    v = np.memmap(path, dtype=np.dtype(props), mode="r", offset=offset, shape=(n,))
    names = {p for p, _t in props}
    f = lambda k: np.asarray(v[k], np.float32)
    rest = sorted((p for p in names if p.startswith("f_rest_")), key=lambda p: int(p[7:]))
    k = len(rest) // 3
    shN = np.stack([f(p) for p in rest], 1).reshape(n, 3, k).transpose(0, 2, 1) if k else np.zeros((n, 0, 3), np.float32)
    q = np.stack([f(f"rot_{i}") for i in range(4)], 1)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return dict(position=np.stack([f("x"), f("y"), f("z")], 1),
                sh0=np.stack([f(f"f_dc_{i}") for i in range(3)], 1), shN=np.ascontiguousarray(shN),
                opacity=1.0 / (1.0 + np.exp(-f("opacity"))),
                scale=np.exp(np.stack([f(f"scale_{i}") for i in range(3)], 1)), rotation=q)

SH_C0 = 0.28209479177387814  # degree-0 SH basis: colour = 0.5 + SH_C0 · f_dc


def read_dots(path: Path) -> dict[str, np.ndarray]:
    """Only what a dot needs, without the SH bands: position (N, 3), rgb (N, 3) = the view-independent colour in
    0..1, opacity (N,) in 0..1."""
    n, props, offset = read_header(Path(path))
    v = np.memmap(path, dtype=np.dtype(props), mode="r", offset=offset, shape=(n,))
    f = lambda k: np.asarray(v[k], np.float32)
    rgb = np.clip(0.5 + SH_C0 * np.stack([f(f"f_dc_{i}") for i in range(3)], 1), 0.0, 1.0)
    return dict(position=np.stack([f("x"), f("y"), f("z")], 1), rgb=rgb,
                opacity=1.0 / (1.0 + np.exp(-f("opacity"))))


def write(path: Path, position, sh0, shN, opacity, scale, rotation) -> None:
    """The standard 3DGS PLY (the layout `read` reads): opacity 0..1 → logit, scale σ → log, SH channel-major."""
    position = np.asarray(position, np.float32)
    n = len(position)
    shN = np.asarray(shN, np.float32).reshape(n, -1, 3)
    k = shN.shape[1]
    op = np.clip(np.asarray(opacity, np.float64), 1e-6, 1 - 1e-6)
    cols = [("x", position[:, 0]), ("y", position[:, 1]), ("z", position[:, 2])]
    cols += [(f"f_dc_{i}", np.asarray(sh0, np.float32)[:, i]) for i in range(3)]
    rest = shN.transpose(0, 2, 1).reshape(n, 3 * k)  # all red, then all green, then all blue
    cols += [(f"f_rest_{i}", rest[:, i]) for i in range(3 * k)]
    cols += [("opacity", np.log(op / (1 - op)))]
    cols += [(f"scale_{i}", np.log(np.maximum(np.asarray(scale, np.float64)[:, i], 1e-12))) for i in range(3)]
    cols += [(f"rot_{i}", np.asarray(rotation, np.float32)[:, i]) for i in range(4)]
    data = np.empty(n, [(c, "<f4") for c, _v in cols])
    for c, v in cols:
        data[c] = v
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n"
    head += "".join(f"property float {c}\n" for c, _v in cols) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(data.tobytes())
