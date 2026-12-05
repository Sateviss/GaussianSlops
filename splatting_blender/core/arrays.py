"""Array links: one number per element of a domain (BLENDER_PLAN.md §5, Arrays).

A domain is a set of elements in a fixed order, split into groups: every decoded frame of each video (one
group per capture), every written frame, every camera, every point (one group). Its identity is the hash of
the handle that defines it (`domain`), so arrays from different domains never mix silently: element-wise math
and consumers check `domain` and the group sizes, and report a mismatch on the node.

Handle:
    {"type": "array", "domain": <hash of the defining handle>, "dtype": "float" | "int" | "bool" | "vector",
     "groups": [{"id": <capture id or "all">, "n": <elements>, "file": <npz, relative to bake_dir>, "key": <name>}],
     "bake_dir": …}                                  # baked arrays
or, for arrays computed in Blender (math nodes), the values in memory: "values": [np.ndarray per group] and no
"file". `to_files` writes those into a job's folder when a worker needs them.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

DTYPES = {"float": np.float64, "int": np.int64, "bool": np.bool_, "vector": np.float64}  # vector: n × 3
_cache: OrderedDict = OrderedDict()
_CACHE_SIZE = 64


class ArrayError(Exception):
    pass


def is_array(h) -> bool:
    return isinstance(h, dict) and h.get("type") == "array"


def is_field(h) -> bool:
    """A field: an Array not made yet. `fn(data handle)` makes it on whatever data the consuming node has (a
    Selection makes it on the Points, Cameras or Frames it filters), like Geometry Nodes fields."""
    return isinstance(h, dict) and h.get("type") == "field"


def dtype_name(a: np.ndarray) -> str:
    if a.ndim == 2:
        return "vector"
    if a.dtype == np.bool_:
        return "bool"
    return "int" if np.issubdtype(a.dtype, np.integer) else "float"


def load(h: dict) -> list[np.ndarray]:
    """Values per group (cached by hash for baked arrays)."""
    if "values" in h:
        return h["values"]
    key = (h.get("hash"), h.get("bake_dir"))
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    root = Path(h.get("bake_dir") or "")
    out, files = [], {}
    try:
        for g in h["groups"]:
            path = root / g["file"]
            if path not in files:
                with np.load(path) as z:
                    files[path] = {k: z[k] for k in z.files}
            a = files[path][g.get("key", "values")]
            if len(a) != g["n"]:
                raise ArrayError(f"{g['id']}: {len(a)} values on disk, {g['n']} expected")
            out.append(a)
    except (OSError, KeyError) as e:
        raise ArrayError(f"can't read the array: {e}") from e
    _cache[key] = out
    while len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return out


def by_id(h: dict) -> dict[str, np.ndarray]:
    return {g["id"]: a for g, a in zip(h["groups"], load(h))}


def make(domain: str, groups: list[dict], values: list[np.ndarray]) -> dict:
    """An in-memory array handle on `domain` with the same groups (id, n) as `groups`."""
    dt = dtype_name(values[0]) if values else "float"
    return dict(type="array", domain=domain, dtype=dt,
                groups=[dict(id=g["id"], n=int(len(v))) for g, v in zip(groups, values)], values=values)


def same_domain(handles: list[dict]) -> dict:
    """The first handle, after checking every handle shares its domain and group sizes."""
    first = handles[0]
    shape = [(g["id"], g["n"]) for g in first["groups"]]
    for h in handles[1:]:
        if h.get("domain") != first.get("domain") or [(g["id"], g["n"]) for g in h["groups"]] != shape:
            raise ArrayError("the arrays belong to different data (another node's output or a filtered copy)")
    return first


def elementwise(fn, args: list) -> tuple[object, dict | None]:
    """Apply `fn(*args)` with numbers broadcast over arrays, group by group. Returns (result, template):
    a plain number when no argument is an array (template None), else a list of arrays per group and the
    array handle whose domain they share."""
    arrays = [a for a in args if is_array(a)]
    if not arrays:
        return fn(*args), None
    if any(a.get("dtype") == "vector" for a in arrays):
        raise ArrayError("this node works on numbers, not vectors: split them with Separate XYZ")
    tpl = same_domain(arrays)
    per = [load(a) if is_array(a) else None for a in args]
    out = []
    with np.errstate(all="ignore"):
        for i in range(len(tpl["groups"])):
            out.append(np.asarray(fn(*[p[i] if p is not None else a for a, p in zip(args, per)])))
    return out, tpl


def describe(h: dict) -> str:
    """'yes/no array, 2 groups, 8510 values'."""
    kind = {"bool": "yes/no", "int": "integer", "float": "number", "vector": "vector"}.get(h.get("dtype"),
                                                                                           h.get("dtype") or "")
    k, n = len(h.get("groups", [])), sum(int(g.get("n", 0)) for g in h.get("groups", []))
    return f"{kind} array, {k} group{'s' if k != 1 else ''}, {n} value{'s' if n != 1 else ''}"


def summary_rows(h: dict) -> list[tuple[str, str]]:
    """(group id, stats) per group: count, min / median / max (or the share of true values)."""
    rows = []
    for g, a in zip(h["groups"], load(h)):
        if len(a) == 0:
            rows.append((g["id"], "empty"))
        elif a.ndim == 2:
            m = a.mean(0)
            rows.append((g["id"], f"{len(a)} vectors, mean ({m[0]:.3g}, {m[1]:.3g}, {m[2]:.3g})"))
        elif a.dtype == np.bool_:
            rows.append((g["id"], f"{int(a.sum())} of {len(a)} true ({a.mean():.0%})"))
        else:
            rows.append((g["id"], f"{len(a)} values, {a.min():.4g} / {np.median(a):.4g} / {a.max():.4g}"))
    return rows


def summary(h: dict) -> list[str]:
    return [f"{i}: {s}" for i, s in summary_rows(h)]


def plot_spec(entries: list[tuple[str, dict]], folder: Path, out_png: Path) -> dict:
    """The spec for `python -m splatting_worker --plot` (the worker's plots.py): one panel per group of each
    (name, array handle), stacked in order. In-memory values are written to `folder` first; paths are absolute."""
    panels = []
    for name, h in entries:
        fh = to_files(h, folder)
        root = Path(fh.get("bake_dir") or "")
        for g in fh["groups"]:
            title = f"{name} · {g['id']}" if name else g["id"]
            base = dict(file=str(root / g["file"]), key=g.get("key", "values"))
            if h.get("dtype") == "vector":  # one panel per component
                panels += [dict(base, title=f"{title} · {c}", dtype="float", component=i) for i, c in enumerate("XYZ")]
            else:
                panels.append(dict(base, title=title, dtype=h.get("dtype", "float")))
    return dict(out=str(out_png), panels=panels)


def to_files(h: dict, folder: Path) -> dict:
    """A JSON-able copy of an in-memory array handle, its values written to `folder/<hash>.npz`."""
    if "values" not in h:
        return h
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{h['hash']}.npz"
    np.savez(folder / name, **{f"g{i}": a for i, a in enumerate(h["values"])})
    groups = [dict(g, file=name, key=f"g{i}") for i, g in enumerate(h["groups"])]
    return {**{k: v for k, v in h.items() if k != "values"}, "groups": groups, "bake_dir": str(folder)}


DISTRIBUTIONS = {"FLOAT": ("UNIFORM", "NORMAL", "EXPONENTIAL", "LOG_NORMAL"), "INT": ("UNIFORM", "POISSON")}


def random_values(n: int, mode: str, seed: int, lo: float, hi: float, probability: float,
                  distribution: str = "UNIFORM", mean: float = 0.0, std_dev: float = 1.0) -> np.ndarray:
    """`n` random values from `seed`. BOOL: true with `probability`. FLOAT: uniform in [lo, hi), normal (mean,
    std_dev), exponential (mean), log-normal (its median = mean, std_dev = spread of the log). INT: uniform in
    [lo, hi] (both ends included) or Poisson (mean). The same seed gives the same values."""
    rng = np.random.default_rng(int(seed))
    if mode == "BOOL":
        return rng.random(n) < probability
    if mode == "INT":
        if distribution == "POISSON":
            return rng.poisson(max(mean, 0.0), n).astype(np.int64)
        a, b = int(np.floor(min(lo, hi))), int(np.floor(max(lo, hi)))
        return rng.integers(a, b + 1, n)
    if distribution == "NORMAL":
        return rng.normal(mean, max(std_dev, 0.0), n)
    if distribution == "EXPONENTIAL":
        return rng.exponential(max(mean, 0.0), n)
    if distribution == "LOG_NORMAL":
        return np.exp(rng.normal(np.log(max(mean, 1e-300)), max(std_dev, 0.0), n))
    return lo + (hi - lo) * rng.random(n)
