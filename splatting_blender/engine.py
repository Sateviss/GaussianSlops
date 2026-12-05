"""Tree evaluation and bake planning (BLENDER_PLAN.md §3).

Every node gets a Result: its hash (type, version, hashed settings, input hashes), its state and its output
handles. Baked nodes read their outputs from `result.json`; light/lazy nodes compute them in-process
(cached by hash). Evaluation never writes to Blender data, so draw() code can call it; results are cached
until `touch()` (any setting/link change) or a job event.
"""

from __future__ import annotations

import traceback
from collections import OrderedDict
from functools import partial
from pathlib import Path

import bpy

from . import prefs as P
from .core import arrays
from .core.bakes import BakeStore
from .core.hashing import node_hash
from .core.jobs import JobManager
from .sockets import accepts_array, convert_value, link_type_of

TREE_IDNAME = "SplattingTreeType"
WORKER_PROTOCOL = 1


class NodeError(Exception):
    """A problem the user must fix (missing input, file not found, …): shown on the node."""


class Result:
    __slots__ = ("hash", "state", "outputs", "inputs", "values", "error", "info", "job", "bake_dir", "record",
                 "resumable")

    def __init__(self):
        self.values: dict = {}
        self.hash = ""
        self.state = "none"  # none, error, waiting, ready, missing, stale, queued, running, baked, failed
        self.outputs: dict = {}
        self.inputs: dict = {}
        self.error = ""
        self.info: dict = {}
        self.job = None
        self.bake_dir: Path | None = None
        self.record: dict | None = None
        self.resumable = False


_gen = 0


def touch(*_args, **_kw):
    """Mark every cached evaluation outdated (property update callbacks, link changes, file loads)."""
    global _gen
    _gen += 1


def generation() -> int:
    return _gen


def _on_job_finished(job):
    tree_name, node_name = job.key
    tree = bpy.data.node_groups.get(tree_name)
    node = tree.nodes.get(node_name) if tree else None
    if job.state == "done" and node is not None and job.hash:
        node.last_hash = job.hash
    if job.hash:
        try:
            BakeStore(P.scene_dir()).append_history(dict(
                event=job.state, tree=tree_name, node=node_name, node_type=job.node_type, hash=job.hash,
                error=job.error or None, seconds=round(job.finished - job.started, 1) if job.started else None))
        except OSError:
            pass
    touch()


JOBS = JobManager(on_finished=_on_job_finished)

_eval_cache: dict[int, tuple] = {}
_light_cache: OrderedDict = OrderedDict()
_LIGHT_CACHE_SIZE = 256


def clear_caches():
    _eval_cache.clear()
    _light_cache.clear()
    touch()


def splatting_trees():
    return [t for t in bpy.data.node_groups if t.bl_idname == TREE_IDNAME]


def results(tree) -> dict[str, Result]:
    key = (_gen, JOBS.revision, str(P.scene_dir()))
    hit = _eval_cache.get(tree.as_pointer())
    if hit and hit[0] == key:
        return hit[1]
    res = _Evaluator(tree).run()
    _eval_cache[tree.as_pointer()] = (key, res)
    return res


def result(node) -> Result:
    return results(node.id_data).get(node.name) or Result()


def is_ours(node) -> bool:
    return hasattr(node, "node_type") and hasattr(node, "kind")


def source_socket(link):
    """Follow reroutes back to the real output socket (None if a reroute is unconnected)."""
    sock = link.from_socket
    seen = 0
    while sock.node.bl_idname == "NodeReroute" and seen < 64:
        links = sock.node.inputs[0].links
        if not links:
            return None
        sock, seen = links[0].from_socket, seen + 1
    return sock


def _input_links(sock):
    links = [l for l in sock.links if l.is_valid and not l.is_muted]
    if sock.is_multi_input:
        links.sort(key=lambda l: l.multi_input_sort_id)
    return links


class _Evaluator:
    def __init__(self, tree):
        self.tree = tree
        self.store = BakeStore(P.scene_dir())
        self.res: dict[str, Result] = {}
        self.visiting: set[str] = set()

    def run(self):
        for n in self.tree.nodes:
            self.node(n)
        return self.res

    def node(self, n) -> Result:
        if n.name in self.res:
            return self.res[n.name]
        r = Result()
        if n.name in self.visiting:
            r.state, r.error = "error", "the tree has a cycle"
            return r
        self.visiting.add(n.name)
        try:
            if is_ours(n):
                self._eval(n, r)
        except NodeError as e:
            r.state, r.error = "error", str(e)
        except Exception as e:  # noqa: BLE001 - a bug in a node must not break the editor
            traceback.print_exc()
            r.state, r.error = "error", f"{type(e).__name__}: {e}"
        self.visiting.discard(n.name)
        self.res[n.name] = r
        return r

    def handle_from(self, sock):
        if sock is None or sock.node.mute or not is_ours(sock.node):
            return None
        return self.node(sock.node).outputs.get(sock.identifier)

    def inputs(self, n) -> tuple[dict, dict]:
        """(data handles per input socket, values of parameter sockets). A parameter socket that takes
        Arrays holds the Array handle itself when one is linked."""
        d, values = {}, {}
        params = n.param_ids()
        for s in n.inputs:
            if not s.enabled:
                continue
            links = _input_links(s)
            hs = [self.handle_from(source_socket(l)) for l in links]
            if s.identifier in params:
                kind = link_type_of(s.bl_idname)
                if not links:
                    values[s.identifier] = convert_value(s.default_value, kind)
                    continue
                h = hs[0] if hs else None
                if h is None:
                    raise NodeError(f"{s.name}: the linked node has an error")
                if arrays.is_array(h) or arrays.is_field(h):
                    if not accepts_array(s.bl_idname):
                        raise NodeError(f"{s.name} takes a single number, not an Array")
                    values[s.identifier] = h
                elif "value" in h:
                    values[s.identifier] = convert_value(h["value"], kind)
                elif not h.get("ready", True):
                    values[s.identifier] = h  # an Array that isn't computed yet: wait for it
                else:
                    raise NodeError(f"{s.name}: the linked node has an error")
                continue
            hs = [h for h in hs if h is not None]
            if link_type_of(s.bl_idname) == "array" and s.identifier not in n.array_inputs:
                for h in hs:
                    if "value" in h:
                        raise NodeError(f"{s.name} needs an Array, the linked node gives a single number")
                    if arrays.is_field(h):
                        raise NodeError(f"{s.name}: {FIELD_NO_DATA}")
            d[s.identifier] = hs if s.is_multi_input else (hs[0] if hs else None)
        return d, values

    def _eval(self, n, r: Result):
        if n.outdated():
            raise NodeError("saved by an older version of the add-on: add this node again (Shift A)")
        inputs, values = self.inputs(n)
        for sid in n.required_inputs:
            if not inputs.get(sid):
                raise NodeError(f"connect {next(s.name for s in n.inputs if s.identifier == sid)}")
        inputs = n.fill_arrays(inputs)
        values = n.fill_values(values, inputs)
        fields = [sid for sid, v in values.items() if arrays.is_field(v)]
        if fields and not n.field_math:
            name = next((s.name for s in n.inputs if s.identifier == fields[0]), fields[0])
            raise NodeError(f"{name}: {FIELD_NO_DATA}")
        inputs = n.convert_inputs(inputs)
        if n.kind == "BAKED":  # an empty set (a filter that kept nothing) can't be baked
            for sid, h in inputs.items():
                if isinstance(h, dict) and h.get("type") in ("cameras", "views", "points", "frames", "splats") and h.get("n") == 0:
                    name = next((s.name for s in n.inputs if s.identifier == sid), sid)
                    what = {"points": "points", "splats": "Gaussians"}.get(h["type"], "frames")
                    raise NodeError(f"{name}: no {what} (an empty set)")
        r.inputs, r.values = inputs, values
        in_hashes = {k: ([h["hash"] for h in v] if isinstance(v, list) else (v["hash"] if v else None))
                     for k, v in inputs.items()}
        r.hash = node_hash(n.node_type, n.node_version, n.hashed_settings(hashable(values)), in_hashes)
        flat = [h for v in inputs.values() for h in (v if isinstance(v, list) else [v] if v else [])]
        flat += [v for v in values.values() if isinstance(v, dict)]
        ready = all(h.get("ready") for h in flat)
        out_hashes = {s.identifier: n.output_hash(r.hash, s.identifier) for s in n.outputs}
        outs_by_id = {s.identifier: s for s in n.outputs}  # by identifier: a key lookup skips hidden sockets
        not_ready = {sid: dict(type=outs_by_id[sid].link_type, hash=oh, ready=False) for sid, oh in out_hashes.items()}

        if n.kind != "BAKED":
            if not ready:
                r.state, r.outputs = "waiting", not_ready
                return
            if fields:  # math on a field: a field too, computed once it reaches a node with data
                r.outputs = {sid: dict(_field_output(n, sid, inputs, values), hash=oh, ready=True)
                             for sid, oh in out_hashes.items()}
                r.info, r.state = {}, "ready"
                return
            key = (n.node_type, r.hash)
            if key in _light_cache:
                _light_cache.move_to_end(key)
                outs, info = _light_cache[key]
            else:
                outs, info = n.compute(inputs, values)
                _light_cache[key] = (outs, info)
                while len(_light_cache) > _LIGHT_CACHE_SIZE:
                    _light_cache.popitem(last=False)
            r.outputs = _with_domains({sid: dict(h, hash=out_hashes[sid], ready=True) for sid, h in outs.items()})
            r.info, r.state = info or {}, "ready"
            return

        key = (self.tree.name, n.name)
        job = JOBS.find(key)
        rec = self.store.result(n.node_type, r.hash)
        r.resumable = self.store.partial_dir(n.node_type, r.hash).is_dir()
        if rec:
            final = self.store.final_dir(n.node_type, r.hash)
            r.state, r.record, r.bake_dir, r.info = "baked", rec, final, rec.get("info", {})
            outs = rec.get("outputs", {})
            r.outputs = _with_domains({sid: (dict(outs[sid], hash=out_hashes[sid], ready=True, bake_dir=str(final))
                                             if sid in outs else not_ready[sid]) for sid in not_ready})
            return
        r.outputs = not_ready
        if ready:
            # Not baked yet: what the bake will do, computed live (Pick Frames: "1258 of 8510 frames").
            r.info = n.preview(inputs, values) or {}
        if job:
            r.state, r.job = job.state, job
            return
        err = self.store.error(n.node_type, r.hash)
        last = JOBS.last(key)
        if err:
            r.state, r.error = "failed", err.get("error", "failed")
        elif last and last.state == "failed" and last.hash in ("", r.hash):
            r.state, r.error = "failed", last.error
        elif n.last_hash and n.last_hash != r.hash and self.store.exists(n.node_type, n.last_hash):
            r.state = "stale"
        else:
            r.state = "missing"
        if not ready and r.state != "failed":
            r.error = "upstream not baked yet (Bake bakes it first)"


FIELD_NO_DATA = ("a field has no data here: link it into a Selection (or another node that has Points, Cameras "
                 "or Frames), or link Points/Cameras to its Random Value for an Array")


def _field_output(n, sid: str, inputs: dict, values: dict) -> dict:
    """Output `sid` of math node `n` as a field: on data, its field inputs are made into Arrays on that data and
    the node computes as usual. The node is looked up by name when used."""
    tree_name, node_name = n.id_data.name, n.name

    def fn(data):
        tree = bpy.data.node_groups.get(tree_name)
        node = tree.nodes.get(node_name) if tree else None
        if node is None:
            raise NodeError(f"{node_name} (part of a field) is gone")
        vals = {k: (v["fn"](data) if arrays.is_field(v) else v) for k, v in values.items()}
        outs, _info = node.compute(inputs, vals)
        return outs[sid]

    return dict(type="field", fn=fn)


def hashable(values: dict) -> dict:
    """Parameter values for hashing and job files: an Array counts by its hash, like any data input."""
    return {k: ({"array": v.get("hash")} if isinstance(v, dict) else v) for k, v in values.items()}


def _with_domains(outputs: dict) -> dict:
    """An Array output may name its domain as another output of the same node (`domain_of`): the domain is
    that output's hash, so it is known before the node has run."""
    for h in outputs.values():
        sid = h.get("domain_of")
        if sid in outputs:
            h["domain"] = outputs[sid]["hash"]
    return outputs


def _jsonable(v, folder: Path):
    """Input handles for job.json: arrays computed in Blender are written into the job's own folder."""
    if isinstance(v, list):
        return [_jsonable(x, folder) for x in v]
    if arrays.is_array(v):
        return arrays.to_files(v, folder)
    if isinstance(v, dict):  # handles carrying an Array (Filter Points' kept-point mask)
        return {k: arrays.to_files(x, folder) if arrays.is_array(x) else x for k, x in v.items()}
    return v


# ---- baking --------------------------------------------------------------------------------------

def _upstream_nodes(n):
    for s in n.inputs:
        for l in _input_links(s):
            src = source_socket(l)
            if src is not None and not src.node.mute and is_ours(src.node):
                yield src.node


def bake(tree, node_name: str) -> list[str]:
    """Queue this node and every missing/stale/failed baked node upstream of it, in dependency order."""
    res = results(tree)
    order: list = []
    seen: set[str] = set()

    def visit(n):
        if n.name in seen:
            return
        seen.add(n.name)
        for u in _upstream_nodes(n):
            visit(u)
        order.append(n)

    visit(tree.nodes[node_name])
    for n in order:
        if res[n.name].state == "error":
            raise NodeError(f"{n.name}: {res[n.name].error}")

    def baked_deps(n, acc=None):
        """Nearest baked nodes upstream (through light/lazy nodes)."""
        acc = set() if acc is None else acc
        for u in _upstream_nodes(n):
            if u.kind == "BAKED":
                acc.add(u.name)
            else:
                baked_deps(u, acc)
        return acc

    queued = []
    for n in order:
        if n.kind != "BAKED" or res[n.name].state not in ("missing", "stale", "failed"):
            continue
        deps = {(tree.name, d) for d in baked_deps(n)}
        JOBS.enqueue((tree.name, n.name), f"{tree.name} / {n.name}", n.gpu, deps,
                     partial(_prepare, tree.name, n.name))
        queued.append(n.name)
    touch()
    return queued


def _prepare(tree_name: str, node_name: str) -> dict:
    """Called by the job queue when the job may start: builds job.json from a fresh evaluation."""
    tree = bpy.data.node_groups.get(tree_name)
    n = tree.nodes.get(node_name) if tree else None
    if n is None:
        raise RuntimeError("the node was deleted")
    touch()
    r = results(tree)[node_name]
    if r.state == "error":
        raise RuntimeError(r.error)
    if r.state == "baked":
        return {"skip": True}
    flat = [h for v in r.inputs.values() for h in (v if isinstance(v, list) else [v] if v else [])]
    flat += [v for v in r.values.values() if isinstance(v, dict)]
    if not all(h.get("ready") for h in flat):
        raise RuntimeError("inputs are not ready")
    python = P.tool("python")
    if not python:
        raise RuntimeError("worker Python not found: set it in the add-on preferences")
    store = BakeStore(P.scene_dir())
    out_dir = store.partial_dir(n.node_type, r.hash)
    spec = dict(
        protocol=WORKER_PROTOCOL, node_type=n.node_type, node_version=n.node_version, hash=r.hash,
        settings=n.hashed_settings(hashable(r.values)), perf=n.perf_settings(), plan=n.job_plan(r.inputs, r.values),
        inputs={k: _jsonable(v, out_dir / "inputs") for k, v in r.inputs.items()},
        arrays={k: _jsonable(v, out_dir / "inputs") for k, v in r.values.items() if isinstance(v, dict)},
        tools=P.tool_paths(),
        out_dir=str(out_dir), scene_dir=str(store.scene_dir), gpu=n.gpu, node=node_name, tree=tree_name,
    )
    return dict(node_type=n.node_type, hash=r.hash, spec=spec, out_dir=out_dir,
                final_dir=store.final_dir(n.node_type, r.hash), python=python)


def bake_users(tree, node_name: str, node_type: str, h: str) -> list:
    """Other running or queued bakes (jobs) that read this bake: queued ones list the node among their
    deps, running ones name its folder in their job.json (Windows can't delete files a worker has open)."""
    key, folder = (tree.name, node_name), f"{node_type}/{h}"
    users = []
    for j in JOBS.active():
        if j.key == key:
            continue
        spec = ""
        if j.out_dir and (Path(j.out_dir) / "job.json").is_file():
            spec = (Path(j.out_dir) / "job.json").read_text(encoding="utf-8").replace("\\\\", "/").replace("\\", "/")
        if key in j.deps or folder in spec:
            users.append(j)
    return users


def free(tree, node_name: str) -> None:
    n = tree.nodes[node_name]
    r = result(n)
    if r.hash:
        for j in bake_users(tree, node_name, n.node_type, r.hash):
            JOBS.cancel(j.key)
    JOBS.cancel((tree.name, node_name))
    if r.hash:
        BakeStore(P.scene_dir()).free(n.node_type, r.hash)
    touch()


def referenced_bakes() -> set[tuple[str, str]]:
    refs = set()
    for tree in splatting_trees():
        res = results(tree)
        for n in tree.nodes:
            if is_ours(n) and n.kind == "BAKED":
                if res.get(n.name) and res[n.name].hash:
                    refs.add((n.node_type, res[n.name].hash))
                if n.last_hash:
                    refs.add((n.node_type, n.last_hash))
    for j in JOBS.active():
        if j.hash:
            refs.add((j.node_type, j.hash))
    return refs
