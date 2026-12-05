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
from .sockets import VALUE_TYPES, accepts_array, convert_value, link_type_of

TREE_IDNAME = "SplattingTreeType"
WORKER_PROTOCOL = 1


class NodeError(Exception):
    """A problem the user must fix (missing input, file not found, …): shown on the node."""


class Result:
    __slots__ = ("hash", "state", "outputs", "inputs", "values", "error", "info", "job", "bake_dir", "record",
                 "resumable", "sources", "node_type", "kind")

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
        self.sources: dict = {}  # input id → [(node key, output id)] of the handles in `inputs` (Viewer names)
        self.node_type = ""
        self.kind = ""


_gen = 0


def touch(*_args, **_kw):
    """Mark every cached evaluation outdated (property update callbacks, link changes, file loads)."""
    global _gen
    _gen += 1


def generation() -> int:
    return _gen


def _on_job_finished(job):
    tree_name, node_name = job.key
    node = resolve_key(tree_name, node_name)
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


# ---- node groups ---------------------------------------------------------------------------------
# A group node (nodes/groups.py) is transparent to the evaluation: a node inside a group is evaluated once per
# group node using it, with that group node's inputs, and hashes exactly as it would outside the group. Results
# of a top-level tree are keyed by node *key*: the group nodes' names on the way down plus the node's name,
# joined by SEP ("Fusion/Fuse Depth"). A group tree shown in the editor shows one instance: the one Tab
# entered last (`show_instance`), else the first found.

GROUP_IDNAME = "SplattingGroupNode"
SEP = "/"
_MAX_DEPTH = 16


def is_group(node) -> bool:
    return node.bl_idname == GROUP_IDNAME


def group_tree(node):
    t = getattr(node, "node_tree", None)
    return t if t is not None and t.bl_idname == TREE_IDNAME else None


def group_output(tree):
    outs = [n for n in tree.nodes if n.bl_idname == "NodeGroupOutput"]
    return next((n for n in outs if n.is_active_output), outs[0] if outs else None)


def _by_id(socks, identifier):
    return next((x for x in socks if x.identifier == identifier), None)


_inst_cache: dict = {}
_shown: dict[str, tuple] = {}


def instances() -> dict[str, list[tuple[str, tuple]]]:
    """Group tree name → [(top-level tree name, group node names on the way down)], every use of it."""
    if _inst_cache.get("gen") == _gen:
        return _inst_cache["map"]
    used = {group_tree(n).name for t in splatting_trees() for n in t.nodes
            if is_group(n) and group_tree(n) is not None and group_tree(n) != t}
    out: dict = {}

    def walk(top, tree, prefix, chain):
        for n in tree.nodes:
            g = group_tree(n) if is_group(n) else None
            if g is None or g.name in chain or len(prefix) >= _MAX_DEPTH:
                continue
            out.setdefault(g.name, []).append((top, (*prefix, n.name)))
            walk(top, g, (*prefix, n.name), chain | {g.name})

    for t in splatting_trees():
        if t.name not in used:
            walk(t.name, t, (), {t.name})
    _inst_cache.update(gen=_gen, map=out)
    return out


def top_trees():
    """Trees evaluated on their own: every Splatting tree no group node uses."""
    used = set(instances())
    return [t for t in splatting_trees() if t.name not in used]


def show_instance(tree_name: str, top: str, prefix: tuple) -> None:
    _shown[tree_name] = (top, tuple(prefix))
    touch()


def instance_of(tree) -> tuple[str, tuple] | None:
    """(top tree name, prefix) of the instance a group tree shows; None for a top-level tree."""
    ins = instances().get(tree.name)
    if not ins:
        return None
    s = _shown.get(tree.name)
    return s if s in ins else ins[0]


def node_key(node) -> tuple[str, str]:
    """(top-level tree name, key) of a node as the editor shows it."""
    return target(node.id_data.name, node.name)


def target(tree_name: str, node_name: str) -> tuple[str, str]:
    """(top tree, key) for a node named in a tree; a key with SEP in a top tree passes through (job keys)."""
    tree = bpy.data.node_groups.get(tree_name)
    inst = instance_of(tree) if tree is not None else None
    if inst is None:
        return tree_name, node_name
    return inst[0], SEP.join((*inst[1], node_name))


def tree_at(top, prefix: tuple):
    """The tree a prefix leads to from a top-level tree (None when a group node on the way is gone)."""
    t = top
    for name in prefix:
        g = t.nodes.get(name) if t is not None else None
        t = group_tree(g) if g is not None and is_group(g) else None
    return t


def resolve_key(top_name: str, key: str):
    """The node a key names (None when gone)."""
    top = bpy.data.node_groups.get(top_name)
    parts = key.split(SEP)
    t = tree_at(top, tuple(parts[:-1])) if top is not None else None
    return t.nodes.get(parts[-1]) if t is not None else None


def key_of(prefix: tuple, node) -> str:
    return SEP.join((*prefix, node.name))


def results(tree) -> dict[str, Result]:
    """Results of a tree's nodes by name; for a group tree, those of the instance it shows."""
    inst = instance_of(tree)
    if inst is None:
        return _results_top(tree)
    top = bpy.data.node_groups.get(inst[0])
    if top is None:
        return {}
    pre = SEP.join(inst[1]) + SEP
    return {k[len(pre):]: r for k, r in _results_top(top).items() if k.startswith(pre) and SEP not in k[len(pre):]}


def all_results(top_name: str) -> dict[str, Result]:
    """Every result of a top-level tree by key, group instances included."""
    top = bpy.data.node_groups.get(top_name)
    return _results_top(top) if top is not None else {}


def _results_top(tree) -> dict[str, Result]:
    key = (_gen, JOBS.revision, str(P.scene_dir()))
    hit = _eval_cache.get(tree.as_pointer())
    if hit and hit[0] == key:
        return hit[1]
    res = _Evaluator(tree).run()
    _eval_cache[tree.as_pointer()] = (key, res)
    return res


def result(node) -> Result:
    top, key = node_key(node)
    return all_results(top).get(key) or Result()


def is_ours(node) -> bool:
    return hasattr(node, "node_type") and hasattr(node, "kind")


def source_socket(link):
    """Follow reroutes and muted nodes back to the real output socket within one tree (None if nothing reaches
    it). The evaluation itself also crosses group boundaries (_walk)."""
    w = _walk(None, link, ())
    return w[3] if w and w[0] == "node" else None


def _walk(top, link, prefix: tuple):
    """Where a link's data comes from, through reroutes, muted nodes (their internal links, as in Blender's own
    trees), Group Input nodes (to the group node's input, one level up) and group nodes (into their Group
    Output). Returns ("node", prefix, node, output socket), ("socket", prefix, unlinked group node input) or None.
    `top` None: stay in the link's tree (no group crossing)."""
    sock = link.from_socket
    for _ in range(512):
        node = sock.node
        if node.bl_idname == "NodeReroute":
            inp = node.inputs[0] if node.inputs else None
        elif node.mute:
            inp = next((il.from_socket for il in node.internal_links if il.to_socket == sock), None)
        elif node.bl_idname == "NodeGroupInput":
            if top is None or not prefix:
                return None
            outer = tree_at(top, prefix[:-1])
            g = outer.nodes.get(prefix[-1]) if outer is not None else None
            inp = _by_id(g.inputs, sock.identifier) if g is not None else None
            prefix = prefix[:-1]
            if inp is not None and not _input_links(inp):
                return ("socket", prefix, inp)
        elif is_group(node) and top is not None:
            inner = group_tree(node)
            go = group_output(inner) if inner is not None else None
            inp = _by_id(go.inputs, sock.identifier) if go is not None else None
            prefix = (*prefix, node.name)
        else:
            return ("node", prefix, node, sock)
        links = _input_links(inp) if inp is not None else []
        if not links:
            return None
        sock = links[0].from_socket
    return None


def _socket_value(sock) -> dict | None:
    """An unlinked group node input as a value handle (its own field on the group node, as in Geometry Nodes)."""
    kind = link_type_of(sock.bl_idname)
    if kind not in VALUE_TYPES or not hasattr(sock, "default_value"):
        return None
    v = convert_value(sock.default_value, kind)
    return dict(type=kind, value=v, hash=f"value-{kind}-{v}", ready=True)


def _input_links(sock):
    links = [l for l in sock.links if l.is_valid and not l.is_muted]
    if sock.is_multi_input:
        links.sort(key=lambda l: l.multi_input_sort_id)
    return links


class _Evaluator:
    """Evaluates one top-level tree, group instances included (results keyed by node key, see SEP)."""

    def __init__(self, tree):
        self.tree = tree
        self.store = BakeStore(P.scene_dir())
        self.res: dict[str, Result] = {}
        self.visiting: set[str] = set()

    def run(self):
        self._run_tree(self.tree, (), {self.tree.name})
        return self.res

    def _run_tree(self, tree, prefix: tuple, chain: set):
        for n in tree.nodes:
            self.node(n, prefix)
            g = group_tree(n) if is_group(n) else None
            if g is not None and g.name not in chain and len(prefix) < _MAX_DEPTH:
                self._run_tree(g, (*prefix, n.name), chain | {g.name})

    def node(self, n, prefix: tuple = ()) -> Result:
        k = key_of(prefix, n)
        if k in self.res:
            return self.res[k]
        r = Result()
        if k in self.visiting:
            r.state, r.error = "error", "the tree has a cycle"
            return r
        self.visiting.add(k)
        try:
            if is_group(n):
                self._eval_group(n, r, prefix)
            elif is_ours(n):
                r.node_type, r.kind = n.node_type, n.kind
                self._eval(n, r, prefix, k)
        except NodeError as e:
            r.state, r.error = "error", str(e)
        except Exception as e:  # noqa: BLE001 - a bug in a node must not break the editor
            traceback.print_exc()
            r.state, r.error = "error", f"{type(e).__name__}: {e}"
        self.visiting.discard(k)
        self.res[k] = r
        return r

    def follow(self, link, prefix: tuple):
        """(handle, (source key, output id)) of what a link brings, across reroutes, mutes and groups."""
        w = _walk(self.tree, link, prefix)
        if w is None:
            return None, None
        if w[0] == "socket":
            return _socket_value(w[2]), None
        _, p, node, sock = w
        if not is_ours(node) or is_group(node):
            return None, None
        return self.node(node, p).outputs.get(sock.identifier), (key_of(p, node), sock.identifier)

    def inputs(self, n, prefix: tuple = (), sources: dict | None = None) -> tuple[dict, dict]:
        """(data handles per input socket, values of parameter sockets). A parameter socket that takes
        Arrays holds the Array handle itself when one is linked. `sources` gets, per data input, where each kept
        handle came from."""
        d, values = {}, {}
        params = n.param_ids()
        for s in n.inputs:
            if not s.enabled:
                continue
            links = _input_links(s)
            fs = [self.follow(l, prefix) for l in links]
            hs = [h for h, _src in fs]
            if s.identifier in params:
                kind = link_type_of(s.bl_idname)
                if not links:
                    values[s.identifier] = convert_value(s.default_value, kind)
                    n.check_param(s.identifier, values[s.identifier])
                    continue
                h = hs[0] if hs else None
                if h is None:
                    raise NodeError(f"{s.name}: the linked node has an error")
                if arrays.is_array(h) or arrays.is_field(h):
                    if not accepts_array(s):
                        raise NodeError(f"{s.name} takes a single number, not an Array")
                    values[s.identifier] = h
                elif "value" in h:
                    values[s.identifier] = convert_value(h["value"], kind)
                    n.check_param(s.identifier, values[s.identifier])
                elif not h.get("ready", True):
                    values[s.identifier] = h  # an Array that isn't computed yet: wait for it
                else:
                    raise NodeError(f"{s.name}: the linked node has an error")
                continue
            kept = [(h, src) for h, src in fs if h is not None]
            hs = [h for h, _src in kept]
            if sources is not None:
                sources[s.identifier] = [src for _h, src in kept]
            if link_type_of(s.bl_idname) == "array" and s.identifier not in n.array_inputs:
                for h in hs:
                    if "value" in h:
                        raise NodeError(f"{s.name} needs an Array, the linked node gives a single number")
                    if arrays.is_field(h):
                        raise NodeError(f"{s.name}: {FIELD_NO_DATA}")
            d[s.identifier] = hs if s.is_multi_input else (hs[0] if hs else None)
        return d, values

    def _eval_group(self, n, r: Result, prefix: tuple):
        """A group node: its outputs are what reaches its Group Output inside, evaluated for this instance; its
        state sums up the bakes inside."""
        r.node_type, r.kind = "group", "GROUP"
        inner = group_tree(n)
        if inner is None:
            raise NodeError("pick a Splatting node group")
        if not n.sockets_match():
            raise NodeError("the group's inputs or outputs changed: they update on the next edit of the tree")
        go = group_output(inner)
        p = (*prefix, n.name)
        for s in n.outputs:
            inp = _by_id(go.inputs, s.identifier) if go is not None else None
            links = _input_links(inp) if inp is not None else []
            if links:
                h, _src = self.follow(links[0], p)
                if h is not None:
                    r.outputs[s.identifier] = h
        states = [self.node(m, p) for m in inner.nodes if is_ours(m) and not is_group(m) and m.kind == "BAKED"]
        states += [self.node(m, p) for m in inner.nodes if is_group(m)]
        names = [st.state for st in states]
        errors = [st for st in states if st.state in ("error", "failed")]
        for st in ("running", "queued"):
            if st in names:
                r.state = st
                break
        else:
            if errors:
                r.state, r.error = "error", "a node inside has an error"
            elif any(x in ("missing", "stale") for x in names):
                r.state = "stale" if "stale" in names else "missing"
            elif names and all(x in ("baked", "ready", "none") for x in names):
                r.state = "baked" if "baked" in names else "ready"
            else:
                r.state = "ready" if not names else "waiting"
        baked = [st for st in states if st.kind == "BAKED"]
        if baked:
            r.info = {"bakes inside": ", ".join(f"{names.count(x)} {x}" for x in
                                                ("baked", "missing", "stale", "queued", "running", "failed", "error")
                                                if names.count(x))}

    def _eval(self, n, r: Result, prefix: tuple = (), k: str = ""):
        k = k or key_of(prefix, n)
        if n.outdated():
            raise NodeError("saved by an older version of the add-on: add this node again (Shift A)")
        inputs, values = self.inputs(n, prefix, r.sources)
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
        not_ready = {sid: dict(type=link_type_of(outs_by_id[sid].bl_idname), hash=oh, ready=False) for sid, oh in out_hashes.items()}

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

        key = (self.tree.name, k)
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

def _upstream(top, prefix: tuple, n):
    """(prefix, node) of each of our nodes feeding n's inputs (for a group node: what feeds its Group Output),
    across reroutes, muted nodes and group boundaries."""
    if is_group(n):
        inner = group_tree(n)
        go = group_output(inner) if inner is not None else None
        socks, prefix = (go.inputs if go is not None else []), (*prefix, n.name)
    else:
        socks = n.inputs
    for s in socks:
        for l in _input_links(s):
            w = _walk(top, l, prefix)
            if w and w[0] == "node" and is_ours(w[2]):
                yield w[1], w[2]


def bake(tree, node_name: str) -> list[str]:
    """Queue this node (a group node: everything feeding its outputs) and every missing/stale/failed baked node
    upstream of it, in dependency order. `tree`/`node_name`: as the editor shows the node (a group tree's
    nodes bake in the instance it shows)."""
    top_name, key = target(tree.name, node_name)
    top = bpy.data.node_groups[top_name]
    res = all_results(top_name)
    start = resolve_key(top_name, key)
    if start is None:
        raise NodeError(f"{node_name} is gone")
    order: list = []
    seen: set[str] = set()

    def visit(prefix, n):
        k = key_of(prefix, n)
        if k in seen:
            return
        seen.add(k)
        for p, u in _upstream(top, prefix, n):
            visit(p, u)
        order.append((prefix, n, k))

    visit(tuple(key.split(SEP)[:-1]), start)
    for _p, n, k in order:
        if res[k].state == "error" and not is_group(n):
            raise NodeError(f"{k}: {res[k].error}")

    def baked_deps(prefix, n, acc=None):
        """Nearest baked nodes upstream (through light/lazy nodes and groups), by key."""
        acc = set() if acc is None else acc
        for p, u in _upstream(top, prefix, n):
            if not is_group(u) and u.kind == "BAKED":
                acc.add(key_of(p, u))
            else:
                baked_deps(p, u, acc)
        return acc

    queued = []
    for prefix, n, k in order:
        if is_group(n) or n.kind != "BAKED" or res[k].state not in ("missing", "stale", "failed"):
            continue
        deps = {(top_name, d) for d in baked_deps(prefix, n)}
        JOBS.enqueue((top_name, k), f"{top_name} / {k}", n.gpu, deps, partial(_prepare, top_name, k))
        queued.append(k)
    touch()
    return queued


def _prepare(tree_name: str, node_name: str) -> dict:
    """Called by the job queue when the job may start: builds job.json from a fresh evaluation. `tree_name`,
    `node_name`: the top-level tree and the node's key."""
    n = resolve_key(tree_name, node_name)
    if n is None:
        raise RuntimeError("the node was deleted")
    touch()
    r = all_results(tree_name)[node_name]
    if r.state == "error":
        raise RuntimeError(r.error)
    if r.state == "baked":
        return {"skip": True}
    flat = [h for v in r.inputs.values() for h in (v if isinstance(v, list) else [v] if v else [])]
    flat += [v for v in r.values.values() if isinstance(v, dict)]
    if not all(h.get("ready") for h in flat):
        raise RuntimeError("inputs are not ready")
    inline = getattr(n, "in_blender", False)  # runs in Blender (Geometry Nodes), not in a worker
    python = P.tool("python")
    if not python and not inline:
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
    prep = dict(node_type=n.node_type, hash=r.hash, spec=spec, out_dir=out_dir,
                final_dir=store.final_dir(n.node_type, r.hash), python=python)
    if inline:
        prep["run"] = partial(n.run_in_blender, r.inputs, r.values)
    return prep


def bake_users(top_name: str, key_: str, node_type: str, h: str) -> list:
    """Other running or queued bakes (jobs) that read this bake: queued ones list the node among their
    deps, running ones name its folder in their job.json (Windows can't delete files a worker has open)."""
    key, folder = (top_name, key_), f"{node_type}/{h}"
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


def cancel(tree, node_name: str) -> None:
    JOBS.cancel(target(tree.name, node_name))
    touch()


def free(tree, node_name: str) -> None:
    top, key = target(tree.name, node_name)
    n = resolve_key(top, key)
    r = all_results(top).get(key) or Result()
    if n is None or is_group(n) or not is_ours(n):
        return
    if r.hash:
        for j in bake_users(top, key, n.node_type, r.hash):
            JOBS.cancel(j.key)
    JOBS.cancel((top, key))
    if r.hash:
        BakeStore(P.scene_dir()).free(n.node_type, r.hash)
    touch()


def referenced_bakes() -> set[tuple[str, str]]:
    """Bake folders the open file uses: every baked node's current hash (each group instance's too) and the
    hash it last baked."""
    refs = set()
    for top in top_trees():
        for r in all_results(top.name).values():
            if r.kind == "BAKED" and r.hash:
                refs.add((r.node_type, r.hash))
    for tree in splatting_trees():
        for n in tree.nodes:
            if is_ours(n) and not is_group(n) and n.kind == "BAKED" and n.last_hash:
                refs.add((n.node_type, n.last_hash))
    for j in JOBS.active():
        if j.hash:
            refs.add((j.node_type, j.hash))
    return refs
