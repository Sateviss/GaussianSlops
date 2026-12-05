"""Shared node behaviour: hashing, performance settings, status line, Bake / Free / Cancel."""

from __future__ import annotations

import time
from pathlib import Path

import bpy

from .. import engine, thumbnails
from .. import prefs as P
from ..core.hashing import output_hash
from ..sockets import apply_shape, idname, retype, set_value, value_socket

STATE_ICON = dict(none="DOT", error="ERROR", waiting="TIME", ready="CHECKMARK", missing="RADIOBUT_OFF",
                  stale="FILE_REFRESH", queued="SORTTIME", running="PLAY", baked="CHECKMARK", failed="CANCEL",
                  cancelled="CANCEL")
STATE_TEXT = dict(none="", error="error", waiting="waiting for upstream", ready="ready", missing="not baked",
                  stale="stale: settings or inputs changed", queued="queued", running="running", baked="baked",
                  failed="failed", cancelled="cancelled")
STATE_COLOR = dict(error=(0.45, 0.15, 0.15), failed=(0.45, 0.15, 0.15), missing=(0.27, 0.27, 0.27),
                   stale=(0.42, 0.33, 0.10), queued=(0.16, 0.24, 0.38), running=(0.14, 0.30, 0.50),
                   baked=(0.17, 0.33, 0.19))


def on_change(self, context):
    """update= callback of every result-changing property."""
    engine.touch()


def plain(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    try:
        return [plain(x) for x in v]
    except TypeError:
        return str(v)


def fmt_seconds(s) -> str:
    if s is None:
        return "?"
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def hardware_line(prog: dict) -> str:
    parts = []
    g = prog.get("gpu") or {}
    if g.get("util") is not None:
        parts.append(f"GPU {g['util']:.0f}%")
    if g.get("mem_used") is not None and g.get("mem_total"):
        parts.append(f"{g['mem_used'] / 1024:.1f}/{g['mem_total'] / 1024:.0f} GB")
    if g.get("temp") is not None:
        parts.append(f"{g['temp']:.0f} °C")
    if prog.get("rss") is not None:
        parts.append(f"RAM {prog['rss'] / 1024:.1f} GB")
    if prog.get("disk_mb"):
        parts.append(f"disk {prog['disk_mb'] / 1024:.1f} GB")
    return " · ".join(parts)


def hardware_warning(prog: dict) -> str:
    g = prog.get("gpu") or {}
    if g.get("mem_used") and g.get("mem_total") and g["mem_used"] > 0.9 * g["mem_total"]:
        return "VRAM above 90 %: lower batch/chunk sizes in Performance"
    if prog.get("ram_used") and prog.get("ram_total") and prog["ram_used"] > 0.92 * prog["ram_total"]:
        return "RAM nearly full: lower cache/read-ahead sizes in Performance"
    return ""


def _op(layout, idname_, text, icon, node, **kw):
    op = layout.operator(idname_, text=text, icon=icon)
    op.tree, op.node = node.id_data.name, node.name
    for k, v in kw.items():
        setattr(op, k, v)
    return op


def fold(layout, owner, prop: str):
    """A collapsible section: a disclosure-triangle toggle for the bool `prop`, and the layout to draw into when it is
    open (None when folded). Blender's layout panels (`panel_prop`) refuse node bodies, so nodes fold this way."""
    open_ = getattr(owner, prop)
    row = layout.row()
    row.alignment = "LEFT"
    row.prop(owner, prop, text=owner.bl_rna.properties[prop].name,
                      icon="TRIA_DOWN" if open_ else "TRIA_RIGHT", emboss=False)
    return layout.column() if open_ else None


class SplattingNode:
    """Mixin for every Splatting node. Subclasses set the class attributes and sockets."""

    bl_width_default = 250

    node_type = ""  # bake folder name and worker entry point
    node_version = 1  # bump when the result for the same settings changes
    kind = "BAKED"  # BAKED (worker), LIGHT (cheap, in Blender, cached), LAZY (no computation)
    gpu = False
    hashed_props: tuple = ()
    perf_props: tuple = ()  # (property, preference key or None)
    required_inputs: tuple = ()
    # Array input → the data input whose elements it covers: a single value linked there (e.g. a Boolean) becomes
    # an Array of that value on the data, one per element, and a field is made on that data. Parameter sockets
    # may be listed too (fields only).
    array_inputs: dict = {}
    field_math = False  # math nodes: field inputs make the output a field (engine._field_output)
    inputs_def: tuple = ()  # (identifier, label, link type, multi)
    params_def: tuple = ()  # (identifier, label, "float"/"int"/"bool", property options incl. default;
    #                          array=True: also takes an Array, per element)
    outputs_def: tuple = ()  # (identifier, label, link type[, True = a value output that may carry an Array])
    input_tips: dict = {}  # data input identifier → tooltip (parameters use their `description` option)
    output_tips: dict = {}  # output identifier → tooltip

    @classmethod
    def param_ids(cls) -> set:
        return {p[0] for p in cls.params_def}

    last_hash: bpy.props.StringProperty(options={"HIDDEN"}, description="Hash of the last finished bake")
    show_perf: bpy.props.BoolProperty(name="Performance", default=False)
    show_thumbnail: bpy.props.BoolProperty(name="Preview", default=True)  # open state of the preview panel

    @classmethod
    def poll(cls, ntree):
        return ntree.bl_idname == engine.TREE_IDNAME

    def init(self, context):
        for ident, label, link_type, multi in self.inputs_def:
            self.inputs.new(idname(link_type), label, identifier=ident, use_multi_input=multi)
        for ident, idn in self.param_idnames():
            s = self.inputs.new(idn, dict((p[0], p[1]) for p in self.params_def)[ident], identifier=ident)
            set_value(s, self.param_opts(ident).get("default"))
        for ident, label, link_type, *array in self.outputs_def:
            self.outputs.new(self.output_idname(link_type, array), label, identifier=ident)
        self.sync_sockets()
        # Nodes that output images show the first one on the node (Blender's own preview flag).
        self.show_preview = any(o[2] in thumbnails.IMAGE_TYPES for o in self.outputs_def)
        engine.touch()

    @classmethod
    def param_idnames(cls) -> list[tuple[str, str]]:
        """(identifier, socket idname) of every parameter: Blender's value socket for its kind and subtype."""
        return [(ident, value_socket(kind, **opts)) for ident, _label, kind, opts in cls.params_def]

    @classmethod
    def param_opts(cls, ident: str) -> dict:
        return next((p[3] for p in cls.params_def if p[0] == ident), {})

    @staticmethod
    def output_idname(link_type, array) -> str:
        return idname(link_type)

    def takes_array(self, sock) -> bool:
        """Whether a value socket also takes (input) or may carry (output) an Array, per the class definition."""
        if sock.is_output:
            return any(o[0] == sock.identifier and o[3:] and o[3] for o in self.outputs_def)
        return bool(self.param_opts(sock.identifier).get("array")) or sock.identifier in self.array_inputs

    def check_param(self, ident: str, value) -> None:
        """A parameter's single value against its min/max (Blender's sockets carry no per-parameter range)."""
        opts = self.param_opts(ident)
        lo, hi = opts.get("min"), opts.get("max")
        name = next((p[1] for p in self.params_def if p[0] == ident), ident)
        for v in (value if isinstance(value, (list, tuple)) else [value]):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if lo is not None and v < lo:
                raise engine.NodeError(f"{name} must be at least {lo:g}")
            if hi is not None and v > hi:
                raise engine.NodeError(f"{name} must be at most {hi:g}")

    def outdated(self) -> bool:
        """True when the node's sockets aren't the ones its class defines (saved by an older add-on version)."""
        want_in = [(i[0], idname(i[2])) for i in self.inputs_def] + self.param_idnames()
        want_out = [(o[0], self.output_idname(o[2], o[3:])) for o in self.outputs_def]
        return ([(s.identifier, s.bl_idname) for s in self.inputs] != want_in
                or [(s.identifier, s.bl_idname) for s in self.outputs] != want_out)

    def add_missing_outputs(self):
        """Outputs the class defines that a saved node lacks are added in their place (links stay), so a node
        type that gains an output needs no re-adding."""
        have = {s.identifier for s in self.outputs}
        for k, (ident, label, link_type, *array) in enumerate(self.outputs_def):
            if ident not in have:
                self.outputs.new(self.output_idname(link_type, array), label, identifier=ident)
                self.outputs.move(len(self.outputs) - 1, k)

    def add_missing_inputs(self):
        """Inputs (data and parameters) the class defines that a saved node lacks, added in their place."""
        want = [(i[0], i[1], idname(i[2]), i[3]) for i in self.inputs_def]
        labels = {p[0]: p[1] for p in self.params_def}
        want += [(ident, labels[ident], idn, False) for ident, idn in self.param_idnames()]
        have = {s.identifier for s in self.inputs}
        for k, (ident, label, idn, multi) in enumerate(want):
            if ident not in have:
                s = self.inputs.new(idn, label, identifier=ident, use_multi_input=multi)
                set_value(s, self.param_opts(ident).get("default"))
                self.inputs.move(len(self.inputs) - 1, k)

    def remove_obsolete_sockets(self):
        """Sockets a saved node has that its class no longer defines (with their links)."""
        want_in = {i[0] for i in self.inputs_def} | {p[0] for p in self.params_def}
        want_out = {o[0] for o in self.outputs_def}
        for socks, want in ((self.inputs, want_in), (self.outputs, want_out)):
            for sock in [s for s in socks if s.identifier not in want]:
                socks.remove(sock)

    def sync_sockets(self):
        """Socket names and tooltips from the class definition (also run on file load, so saved trees pick
        up renamed labels and new tooltips, and gained or dropped sockets)."""
        self.remove_obsolete_sockets()
        self.add_missing_inputs()
        self.add_missing_outputs()
        self.retype_sockets()
        want_in = {i[0]: (i[1], self.input_tips.get(i[0], "")) for i in self.inputs_def}
        want_in.update({p[0]: (p[1], p[3].get("description", "")) for p in self.params_def})
        want_out = {o[0]: (o[1], self.output_tips.get(o[0], "")) for o in self.outputs_def}
        for socks, want in ((self.inputs, want_in), (self.outputs, want_out)):
            for s in socks:
                name, tip = want.get(s.identifier, (s.name, s.description))
                if s.name != name:
                    s.name = name
                if s.description != tip:
                    s.description = tip

    def retype_sockets(self):
        """Sockets whose type differs from the class definition (saved with the add-on's own value sockets, or a
        changed link type) are replaced in place, links and values kept; every socket gets its shape."""
        want = dict([(i[0], idname(i[2])) for i in self.inputs_def] + self.param_idnames())
        want_out = {o[0]: self.output_idname(o[2], o[3:]) for o in self.outputs_def}
        for socks, w in ((self.inputs, want), (self.outputs, want_out)):
            for s in list(socks):
                if s.identifier in w and s.bl_idname != w[s.identifier]:
                    retype(socks, s, w[s.identifier])
            for s in socks:
                apply_shape(s)

    def free(self):
        engine.touch()

    def copy(self, node):
        self.last_hash = ""
        engine.touch()

    # ---- evaluation hooks ----------------------------------------------------------------------
    def hashed_settings(self, values: dict) -> dict:
        """Result-changing settings: node properties plus the resolved parameter sockets (`values`)."""
        return {**{p: plain(getattr(self, p)) for p in self.hashed_props}, **values}

    def perf_settings(self) -> dict:
        """Node values; 0 / empty means "use the machine default from the preferences". Never hashed."""
        defaults = P.perf_defaults()
        out = {}
        for prop, pref_key in self.perf_props:
            v = plain(getattr(self, prop))
            out[prop] = defaults.get(pref_key, v) if (pref_key and not v) else v
        return out

    def fill_arrays(self, inputs: dict) -> dict:
        """Single values and fields on the array_inputs as Arrays on their data (left as they are while it is
        unlinked)."""
        return self._fill(inputs, inputs)

    def fill_values(self, values: dict, inputs: dict) -> dict:
        """The same for parameter sockets named in array_inputs (Set Point Colour's Colour)."""
        return self._fill(values, inputs)

    def _fill(self, target: dict, inputs: dict) -> dict:
        from .points import fill_array, fill_field

        for sid, data_id in self.array_inputs.items():
            h, data = target.get(sid), inputs.get(data_id)
            if not (isinstance(h, dict) and data):
                continue
            if "value" in h and target is inputs:
                target = {**target, sid: fill_array(data, h)}
            elif h.get("type") == "field":
                target = {**target, sid: fill_field(data, h)}
        return target

    def convert_inputs(self, inputs: dict) -> dict:
        return inputs

    def preview(self, inputs: dict, values: dict) -> dict:
        """BAKED nodes, before baking: info about what the bake will produce, computed in Blender (cheap).
        Raise NodeError for settings that can't work."""
        return {}

    def job_plan(self, inputs: dict, values: dict) -> dict:
        """BAKED nodes: work decided in Blender and handed to the worker as `plan` in job.json (e.g. which
        frames to write), so the logic exists once. Derived from inputs and hashed settings only."""
        return {}

    def output_hash(self, node_hash: str, sid: str) -> str:
        """Hash of one output. Default: the node's hash + the output name. A node whose outputs depend on
        different parts of its settings overrides this, so changing one part keeps the other outputs' bakes."""
        return output_hash(node_hash, sid)

    def compute(self, inputs: dict, values: dict):
        """LIGHT/LAZY nodes: return ({output id: handle data}, {info key: text}). `values` holds the
        parameter sockets' values (linked or typed in)."""
        raise NotImplementedError

    # ---- drawing -------------------------------------------------------------------------------
    def draw_settings(self, context, layout):
        for p in self.hashed_props:
            layout.prop(self, p, slider=True)

    def draw_perf(self, context, layout):
        if not self.perf_props:
            return
        body = fold(layout, self, "show_perf")
        if body is not None:
            col = body.column(align=True)
            for prop, _pref in self.perf_props:
                col.prop(self, prop)
            col.label(text="0 = machine default (preferences)", icon="INFO")

    def draw_buttons(self, context, layout):
        self.draw_settings(context, layout)
        self.draw_status(context, layout, full=False)
        if self.show_preview:
            thumbnails.draw(self, layout, engine.result(self).outputs)
        self.draw_perf(context, layout)

    def draw_buttons_ext(self, context, layout):
        if any(o[2] in thumbnails.IMAGE_TYPES for o in self.outputs_def):
            layout.prop(self, "show_preview", text="Show Preview")
        self.draw_settings(context, layout)
        params = [s for s in self.inputs if s.identifier in self.param_ids() and not s.is_linked]
        if params:
            col = layout.column(align=True)
            for s in params:
                col.prop(s, "default_value", text=s.name)
        self.draw_status(context, layout, full=True)
        self.draw_perf(context, layout)
        r = engine.result(self)
        if r.hash:
            layout.label(text=f"hash {r.hash}", icon="KEY_HLT")
        folder = r.bake_dir or (r.job.out_dir if r.job and r.job.out_dir else None)
        if folder is None and self.kind == "BAKED" and r.hash:
            from ..core.bakes import BakeStore

            p = BakeStore(P.scene_dir()).partial_dir(self.node_type, r.hash)
            folder = p if p.exists() else None
        if folder:
            op = layout.operator("splatting.open_folder", text="Open bake folder", icon="FILE_FOLDER")
            op.path = str(folder)
            self.draw_log(layout, Path(folder) / "log.txt")

    def draw_log(self, layout, log: Path, lines: int = 14):
        if not log.is_file():
            return
        try:
            with open(log, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace").splitlines()[-lines:]
        except OSError:
            return
        box = layout.box()
        box.label(text="Log", icon="TEXT")
        col = box.column(align=True)
        col.scale_y = 0.7
        for line in tail:
            col.label(text=line[:120])

    def draw_status(self, context, layout, full: bool):
        r = engine.result(self)
        col = layout.column(align=True)
        if r.state == "running" and r.job:
            prog = r.job.progress or {}
            f = float(prog.get("fraction", 0.0))
            eta = prog.get("eta")
            text = f"{prog.get('message') or 'running'} · {f * 100:.0f}%" + (f" · {fmt_seconds(eta)} left" if eta else "")
            col.progress(factor=f, type="BAR", text=text)
            hw = hardware_line(prog)
            if hw:
                col.label(text=hw, icon="MEMORY")
            warn = hardware_warning(prog)
            if warn:
                col.label(text=warn, icon="ERROR")
        elif r.state != "none":
            text = STATE_TEXT.get(r.state, r.state)
            if r.state == "baked" and r.record:
                text += f" · {fmt_seconds(r.record.get('timings', {}).get('total'))}"
            if r.state in ("missing", "stale") and r.resumable:
                text += " (partial bake, resumes)"
            col.label(text=text, icon=STATE_ICON.get(r.state, "DOT"))
        if r.error:
            for chunk in _wrap(r.error, 60 if not full else 90)[: (2 if not full else 12)]:
                col.label(text=chunk)
        info = r.info or {}
        for k, v in list(info.items())[: (6 if not full else 50)]:
            col.label(text=f"{k}: {v}" if not str(k).startswith("_") else str(v))

        if self.kind == "BAKED":
            row = layout.row(align=True)
            active = r.state in ("queued", "running")
            if active:
                _op(row, "splatting.cancel", "Cancel", "X", self)
            else:
                sub = row.row(align=True)
                sub.enabled = r.state in ("missing", "stale", "failed")
                _op(sub, "splatting.bake", "Bake", "RENDER_STILL", self)
            sub = row.row(align=True)
            sub.enabled = not active and (r.state in ("baked", "failed") or r.resumable)
            _op(sub, "splatting.free", "Free", "TRASH", self)


def _wrap(text: str, width: int) -> list[str]:
    out, line = [], ""
    for word in str(text).split():
        if len(line) + len(word) + 1 > width and line:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return out or [""]


def state_color(node):
    r = engine.result(node)
    return STATE_COLOR.get(r.state)


_last_colors: dict = {}


def refresh_colors():
    """Node colour = bake state. Called from the timer (draw code may not write to nodes)."""
    for tree in engine.splatting_trees():
        for n in tree.nodes:
            if not engine.is_ours(n):
                continue
            c = state_color(n)
            want = (c is not None, tuple(round(x, 3) for x in c) if c else None)
            key = (tree.as_pointer(), n.as_pointer())
            if _last_colors.get(key) == want:
                continue
            _last_colors[key] = want
            if c is None:
                if n.use_custom_color:
                    n.use_custom_color = False
            else:
                n.use_custom_color = True
                n.color = c


def now() -> float:
    return time.time()
