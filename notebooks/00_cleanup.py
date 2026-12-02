import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="00 · Disk usage and cleanup")

with app.setup:
    import json
    import math
    import os
    import shutil
    import time
    from pathlib import Path

    import marimo as mo
    import networkx as nx
    import plotly.graph_objects as go

    # What the pipeline writes inside a scene folder (glob patterns relative to data/<scene>/), with a short label.
    # Hashes in the folder names mean every settings change made a new folder; old ones pile up.
    ARTIFACTS = [
        ("frames/*", "extracted frames"),
        ("scores/*", "frame sharpness scores"),
        ("colmap/*", "COLMAP workspace (database + models)"),
        ("colmap/*/sparse/*", "mapping run"),
        ("colmap/*/sparse/*/*/", "sparse model"),  # trailing / = folders only (not map_cfg.json)
        ("undistorted/*", "undistorted dataset"),
        ("undistorted/*/depth_prior/raw_*", "Depth Anything maps"),
        ("undistorted/*/depth_prior/points_*", "depth-prior points"),
        ("undistorted/*/mvs/pm_*", "PatchMatch workspace"),
        ("undistorted/*/mvs/pm_*/stereo", "PatchMatch depth maps"),
        ("undistorted/*/mvs/pm_*/fused_*.ply", "stereo fusion (raw)"),
        ("undistorted/*/mvs/pm_*/points_*", "stereo points"),
        ("undistorted/*/mvs/pm_*/prompt_*", "Prompt Depth Anything maps"),
        ("undistorted/*/mvs/pm_*/prompt_*/points_*", "prompted-depth points"),
        ("undistorted/*/init_points/*.ply", "exported init points"),
        ("undistorted/*/masks/*", "masks"),
        ("undistorted/*/gsplat/*", "gsplat run"),
        ("undistorted/*/gsplat/*/splats_clean_*.ply", "cleaned splats"),
        ("undistorted/*/gsplat/*/export/*.ply", "viewer export"),
    ]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Disk usage and cleanup

    Every settings change in notebooks 01–03 writes a new folder (the hash in its name), so old frames, COLMAP
    workspaces, depth maps and training runs pile up. This notebook measures them and deletes the ones you pick.

    Sizes are real disk usage; links (e.g. a PatchMatch workspace's `images`) are not followed, so nothing is
    counted twice. **In use** marks items that the latest run of a step (`runs/<step>.json`) points at or into:
    deleting those means redoing that step. Section 2 draws every artifact with what it was made from (media on the
    left, splats on the right); picking there ticks it, and what was made from it, for deletion.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Helpers
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Disk usage of every folder and file under a scene in one pass (bottom-up), without following links.
    """)


@app.function
def disk_usage(root: Path) -> dict:
    """{path: bytes on disk} for every folder and file under `root`."""
    sizes = {}
    for d, dirs, files in os.walk(root, topdown=False):
        total = 0
        for f in files:
            p = Path(d) / f
            sizes[p] = os.lstat(p).st_blocks * 512
            total += sizes[p]
        for sub in dirs:
            p = Path(d) / sub
            total += sizes.get(p, os.lstat(p).st_blocks * 512)  # a linked folder counts as the link only
        sizes[Path(d)] = total
    return sizes


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Human-readable size.
    """)


@app.function
def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Lists a scene's artifacts with size, date, and which steps' latest results point at or into them.
    """)


@app.function
def scene_items(scene_dir: Path) -> list[dict]:
    sizes = disk_usage(scene_dir)
    latest = {f.stem: f.read_text() for f in (scene_dir / "runs").glob("*.json")}
    rows = []
    for pattern, kind in ARTIFACTS:
        for p in sorted(scene_dir.glob(pattern)):
            if p.is_symlink():
                continue
            # a step "uses" p if its latest record names p or something inside it
            used = sorted(step for step, text in latest.items() if f'{p}"' in text or f"{p}/" in text)
            rows.append(dict(
                scene=scene_dir.name, item=str(p.relative_to(scene_dir)), kind=kind,
                size=human(sizes.get(p, 0)), bytes=sizes.get(p, 0),
                modified=time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
                in_use=", ".join(used), path=str(p),
            ))
    return rows


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Deletes one item (folder or file, plus the `.json` / `.vis` written next to exported and fused point files). Refuses anything outside the data folder or a whole scene.
    """)


@app.function
def delete_item(path: Path, data_root: Path) -> None:
    path, data_root = Path(path), Path(data_root).resolve()
    if data_root not in path.resolve().parents or path.resolve().parent == data_root:
        raise ValueError(f"refusing to delete {path}: not an item inside a scene under {data_root}")
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()
        for extra in (path.with_suffix(".json"), Path(f"{path}.vis")):
            if extra.exists() and path.suffix == ".ply":
                extra.unlink()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Lineage: which artifact was made from which. Media from `scene.json`; links from the run log (each step's input paths → output paths, names like `init` or `masks` matched to the artifact of that name in the same dataset), from the source folders an init-points export lists in its `.json`, and from nesting; only direct links are kept. Logged paths that are gone show as *deleted*.
    """)


@app.function
def lineage_graph(scene_dir: Path, rows: list[dict]) -> nx.DiGraph:
    """Which artifact was made from which, for one scene: media (`scene.json`) → frames → COLMAP → … → splats.
    Links come from `runs/history.jsonl` (paths a step read, in its params → paths it wrote, in its result; bare
    names such as `init`, `masks` or `cloud` are matched to an artifact of the same dataset or workspace, capture
    keys to their media) and from nesting (an artifact inside another was made from it). A transitive reduction
    keeps only the direct links. Logged paths that are gone become `deleted` nodes."""
    G = nx.DiGraph()
    nodes = {Path(r["path"]): r for r in rows if r["scene"] == scene_dir.name}
    for p, r in nodes.items():
        G.add_node(str(p), kind=r["kind"], name=p.name, size=r["size"], bytes=r["bytes"], modified=r["modified"],
                   exists=True)
    scene = json.loads((scene_dir / "scene.json").read_text()) if (scene_dir / "scene.json").exists() else {}
    media = {}
    for c in scene.get("captures", []):
        media[c["key"]] = m = f"media:{c['key']}"
        files = c.get("files", [])
        G.add_node(m, kind=f"media ({c.get('kind', '?')})", size="", bytes=0, modified="", exists=True,
                   name=f"{c['key'].split('/')[0]} / " + (Path(files[0]).name if len(files) == 1 else f"{len(files)} files"))
        for p, r in nodes.items():  # frames folders hold one sub-folder per capture; scores one file per capture
            if (r["kind"] == "extracted frames" and (p / c["key"]).is_dir()) or \
                    (r["kind"] == "frame sharpness scores" and p.stem == c["key"].replace("/", "__")):
                G.add_edge(m, str(p))

    def node_of(path: str):
        """The deepest artifact containing `path`, or a `deleted` node for a logged path that is gone."""
        path = Path(path)
        if scene_dir not in path.parents:
            return None
        if not path.exists() and path not in nodes:
            rel = path.relative_to(scene_dir)
            kind = next((k for pat, k in ARTIFACTS if len(Path(pat).parts) == len(rel.parts) and rel.match(pat)), "file")
            G.add_node(str(path), kind=f"deleted {kind}", name=path.name, size="", bytes=0, modified="", exists=False)
            return str(path)
        return next((str(a) for a in (path, *path.parents) if a in nodes), None)

    def strings(v, nested=False):
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            for k, x in v.items():
                if nested:
                    yield k  # e.g. write_frames' filters are keyed by capture
                yield from strings(x, True)
        elif isinstance(v, (list, tuple)):
            for x in v:
                yield from strings(x, True)

    def by_name(s: str, near: str):
        """An artifact named `s` (or `s`.ply) closest to `near` in the folder tree."""
        hits = [p for p in nodes if s in (p.name, p.stem) and p.parts[:len(scene_dir.parts) + 2] == Path(near).parts[:len(scene_dir.parts) + 2]]
        return str(max(hits, key=lambda p: len(Path(*[a for a, b in zip(p.parts, Path(near).parts) if a == b]).parts))) if hits else None

    def link(u, v):
        if u and v and u != v and not (G.has_node(v) and G.has_node(u) and nx.has_path(G, v, u)):
            G.add_edge(u, v)

    for p in nodes:  # nesting first: certain, so a log entry can't reverse it
        a = next((a for a in p.parents if a in nodes), None)
        if a is not None:
            link(str(a), str(p))
    hist = scene_dir / "runs" / "history.jsonl"
    for line in (hist.read_text().splitlines() if hist.exists() else []):
        rec = json.loads(line)
        outs = {node_of(s) for s in strings(rec.get("result") or {}) if s.startswith("/")} - {None}
        roots = [Path(s) for s in strings(rec.get("params") or {}) if s.startswith("/")]
        for s in strings(rec.get("params") or {}):
            if s.startswith("/"):
                ins = [node_of(s)]
            elif s in media:
                ins = [media[s]]
            elif "/" in s:  # a path relative to another param, e.g. train's `finetune` (relative to `dataset`)
                ins = [node_of(str(r / s)) for r in roots if (r / s) in nodes or (r / s).exists()]  # (not model ids like org/name)
            else:
                ins = [by_name(s, o) for o in outs]
            for u in ins:
                for o in outs:
                    link(u, o)
    direct = []  # exported init points name their source folders in the .json next to them: kept as direct links
    for p, r in nodes.items():
        j = p.with_suffix(".json")
        if r["kind"] == "exported init points" and j.exists():
            for s in json.loads(j.read_text()).get("source_dirs", {}).values():
                if (u := node_of(s)) and u != str(p):
                    link(u, str(p))
                    direct.append((u, str(p)))
    for p in list(G):  # deleted nodes nest too
        if not G.nodes[p]["exists"] and not p.startswith("media:"):
            a = next((str(a) for a in Path(p).parents if str(a) in G), None)
            link(a, p)
    R = nx.transitive_reduction(G)
    R.add_nodes_from(G.nodes(data=True))
    R.add_edges_from(e for e in direct if G.has_edge(*e))  # a cloud the export holds stays linked to it directly
    return R


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Lays a scene's lineage out left to right for Plotly: column = longest chain of steps from the media, order within a column by a few sweeps that pull each artifact next to its sources and products (fewer crossing lines). Deleted artifacts show only where something that still exists was made from them. Returns the figure and the node behind each dot.
    """)


@app.function
def lineage_figure(G: nx.DiGraph, scene_dir: Path, picked=frozenset(), downstream=frozenset(), revision=""
                   ) -> tuple[go.Figure, list[str]]:
    keep = [n for n, d in G.nodes(data=True)
            if d["exists"] or any(G.nodes[x]["exists"] for x in nx.descendants(G, n))]
    H = G.subgraph(keep)
    order = list(nx.topological_sort(H))
    col = {}
    for n in order:
        col[n] = max((col[p] + 1 for p in H.predecessors(n)), default=0)
    cols = {}
    for n in sorted(order, key=lambda n: H.nodes[n]["name"]):
        cols.setdefault(col[n], []).append(n)
    pos = {}

    def place():
        for c in cols.values():
            for i, n in enumerate(c):
                pos[n] = i - (len(c) - 1) / 2

    place()
    mean = lambda xs, d: sum(xs) / len(xs) if xs else d
    for _ in range(4):  # barycentre sweeps: forward by sources, backward by products
        for nbrs, cs in ((H.predecessors, sorted(cols)), (H.successors, sorted(cols, reverse=True))):
            for c in cs:
                cols[c].sort(key=lambda n: mean([pos[m] for m in nbrs(n)], pos[n]))
                place()
    colour = lambda d, k: ("#bbbbbb" if not d["exists"] else "#4c78a8" if k.startswith("media") else
                           "#e45756" if any(w in k for w in ("gsplat", "splats", "export")) else
                           "#f58518" if any(w in k for w in ("depth", "patchmatch", "stereo", "points", "masks")) else
                           "#54a24b" if "undistorted" in k else "#72b7b2")
    short = lambda s, k=20: s if len(s) <= k else s[:k // 2 - 1] + "…" + s[-(k // 2):]
    nodes = list(H)
    ex, ey = [], []
    for u, v in H.edges:
        ex += [col[u], col[v], None]
        ey += [pos[u], pos[v], None]
    d = [H.nodes[n] for n in nodes]
    fig = go.Figure([
        go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#cccccc", width=1), hoverinfo="skip", showlegend=False),
        go.Scatter(
            x=[col[n] for n in nodes], y=[pos[n] for n in nodes], mode="markers+text",
            text=[short(x["name"]) for x in d], textposition="top center", textfont=dict(size=10),
            marker=dict(size=[8 + 4 * math.log10(max(x["bytes"], 1 << 20) / (1 << 20)) for x in d],
                        color=[colour(x, x["kind"].lower()) for x in d], symbol=["circle" if x["exists"] else "circle-open" for x in d],
                        opacity=[1.0 if not (picked or downstream) or n in picked or n in downstream else 0.25
                                 for n in nodes],
                        line=dict(width=[4 if n in picked else 2.5 if n in downstream else 1 for n in nodes],
                                  color=["#d62728" if n in picked or n in downstream else "#333333" for n in nodes])),
            customdata=[[x["kind"], x["name"], " · ".join(y for y in (x["size"], x["modified"]) if y),
                         n.removeprefix(f"{scene_dir}/")] for n, x in zip(nodes, d)],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]}<br>%{customdata[3]}<extra></extra>",
            showlegend=False,
        ),
    ])
    tallest = max(len(c) for c in cols.values())
    fig.update_layout(height=max(400, 70 * tallest), margin=dict(l=10, r=10, t=10, b=10), # "event+select": a click selects the dot, and marimo passes marker clicks on only as that selection
                      # (its plain click handler skips markers-only traces); uirevision keeps the zoom across redraws
                      # if Plotly gets to update the same chart, while a new selectionrevision per redraw drops Plotly's
                      # own selection (kept, it drifts from the picks: clicking a still-selected dot unselects it in Plotly)
                      clickmode="event+select", selectionrevision=revision, uirevision=str(scene_dir),
                      xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="rgba(0,0,0,0)")
    return fig, nodes


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1 · Scan
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Rescan trigger: deleting bumps it, so the scan below reruns by itself.
    """)


@app.cell
def _():
    get_scan, set_scan = mo.state(0)
    get_last, set_last = mo.state("")  # result of the last delete, shown above the scan (the delete cell reruns empty)
    rescan_btn = mo.ui.button(label="Rescan", on_click=lambda _: set_scan(lambda n: n + 1))
    return get_last, get_scan, rescan_btn, set_last, set_scan


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Measures every scene under `data/` and shows the free space on that disk, totals per scene, and a treemap of where the space goes (click a box to zoom in).
    """)


@app.cell
def _(get_last, get_scan, rescan_btn):
    get_scan()
    data_root = mo.notebook_dir().parent / "data"
    scenes = sorted(p for p in data_root.iterdir() if p.is_dir())
    with mo.status.spinner(title="Measuring scene folders"):
        items = [r for s in scenes for r in scene_items(s)]
        scene_bytes = {s.name: disk_usage(s).get(s, 0) for s in scenes}
    _du = shutil.disk_usage(data_root)

    # Treemap: scene → artifact → nested artifacts (a box's parent is the closest listed folder containing it).
    _paths = {r["path"] for r in items}
    _parent = lambda r: next((str(a) for a in Path(r["path"]).parents if str(a) in _paths), r["scene"])
    _fig = go.Figure(go.Treemap(
        ids=list(scene_bytes) + [r["path"] for r in items],
        labels=list(scene_bytes) + [f"{Path(r['item']).name}<br>{r['kind']}" for r in items],
        parents=["data"] * len(scene_bytes) + [_parent(r) for r in items],
        values=list(scene_bytes.values()) + [r["bytes"] for r in items],
        customdata=[human(b) for b in scene_bytes.values()] + [r["size"] for r in items],
        branchvalues="total", hovertemplate="%{label}<br>%{customdata}<extra></extra>",
    ))
    _fig.update_layout(height=420, margin=dict(l=0, r=0, t=0, b=0))
    mo.vstack([
        mo.callout(mo.md(get_last()), kind="success") if get_last() else mo.md(""),
        mo.hstack([rescan_btn, mo.md(
            f"Data disk: **{human(_du.free)} free** of {human(_du.total)}. "
            + " · ".join(f"`{k}` **{human(v)}**" for k, v in scene_bytes.items())
        )], justify="start", gap=1),
        mo.ui.plotly(_fig),
    ])
    return data_root, items


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2 · Where each artifact comes from
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Builds the lineage of every scene; pick the scene to show, and whether picking an artifact also picks everything made from it.
    """)


@app.cell
def _(data_root, items):
    lineage = {s: lineage_graph(data_root / s, items) for s in sorted({r["scene"] for r in items})}
    mo.stop(not lineage, mo.md("_No artifacts yet._"))
    lineage_scene_in = mo.ui.dropdown(list(lineage), value=next(iter(lineage)), label="Scene")
    lineage_down_in = mo.ui.switch(value=True, label="Picking an artifact also picks everything made from it")
    # Picked artifacts (node ids). Self loops: the graph cell sets them from its own chart's clicks and must redraw.
    get_lineage_picks, set_lineage_picks = mo.state(frozenset(), allow_self_loops=True)
    lineage_clear_btn = mo.ui.button(label="Clear picks", on_click=lambda _: set_lineage_picks(frozenset()))
    mo.hstack([lineage_scene_in, lineage_down_in, lineage_clear_btn], justify="start", gap=2)
    return (
        get_lineage_picks,
        lineage,
        lineage_down_in,
        lineage_scene_in,
        set_lineage_picks,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Every artifact of the scene, media on the left, splats on the right; dot size = disk usage, hover for details. Scroll or drag to zoom, double-click to reset. **Pick** with a click (click again to unpick) or add several with Box/Lasso select in the toolbar; **Clear picks** starts over. The graph redraws with the picks outlined thick red and what was made from them thin red (the rest fades), and they are ticked in the table of section 3. Colours: blue media, teal COLMAP, green undistorted dataset, orange depth/points/masks, red splats, grey open = deleted.
    """)


@app.cell(expand_output=True)
def _(
    data_root,
    get_lineage_picks,
    lineage,
    lineage_down_in,
    lineage_scene_in,
    set_lineage_picks,
):
    _G = lineage[lineage_scene_in.value]
    _picked = get_lineage_picks() & set(_G)
    _down = ({d for n in _picked for d in nx.descendants(_G, n)} - _picked) if lineage_down_in.value else set()
    _fig, lineage_nodes = lineage_figure(_G, data_root / lineage_scene_in.value, _picked, _down,
                                         revision=str(hash(_picked)))  # new per pick set: Plotly drops its own selection


    def _on_pick(points):
        """A click toggles one artifact; a box/lasso selection adds everything in it."""
        _hit = [lineage_nodes[i] for p in points or [] if p.get("curveNumber", 1) == 1
                and (i := p.get("pointIndex", p.get("pointNumber"))) is not None]
        if len(_hit) == 1:
            set_lineage_picks(lambda s: s ^ {_hit[0]})
        elif _hit:
            set_lineage_picks(lambda s: s | set(_hit))


    lineage_plot = mo.ui.plotly(_fig, on_change=_on_pick)
    lineage_plot


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    What the graph picks: the chosen artifacts and (switch on) everything made from them that still exists. Media files and deleted artifacts aren't deleted themselves, only what came from them.
    """)


@app.cell
def _(get_lineage_picks, lineage, lineage_down_in, lineage_scene_in):
    _G = lineage[lineage_scene_in.value]
    _sel = get_lineage_picks() & set(_G)
    _all = _sel | ({d for n in _sel for d in nx.descendants(_G, n)} if lineage_down_in.value else set())
    graph_picks = {n for n in _all if _G.nodes[n]["exists"] and not n.startswith("media:")}
    mo.md(f"Picked on the graph: **{len(_sel)}**"
          + (f", with everything made from them **{len(graph_picks)}** artifact(s), ticked in the table below: "
             + ", ".join(f"`{_G.nodes[n]['name']}`" for n in sorted(graph_picks)) if graph_picks else
             " (click a dot or box-select some).") )
    return (graph_picks,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3 · Pick what to delete
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    All artifacts, nested ones right under their folder. Tick rows to delete (picks on the graph above arrive ticked; picking there again resets the ticks); picking a folder includes everything in it.
    """)


@app.cell
def _(graph_picks, items):
    table = mo.ui.table(
        # size holds bytes (so the column sorts by number) and is shown human-readable through format_mapping
        [{k: r["bytes"] if k == "size" else r[k] for k in ("scene", "item", "kind", "size", "modified", "in_use")} for r in items],
        format_mapping={"size": human}, text_justify_columns={"size": "right"},
        selection="multi", page_size=25, label="Artifacts (sorted by type, then path)",
        initial_selection=[i for i, r in enumerate(items) if r["path"] in graph_picks],
    )
    table
    return (table,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Sums up the selection (items inside another selected folder count once) and asks for confirmation.
    """)


@app.cell
def _(data_root, items, table):
    _by_key = {(r["scene"], r["item"]): r for r in items}
    _sel = [_by_key[(r["scene"], r["item"])] for r in table.value]
    _paths = {Path(r["path"]) for r in _sel}
    to_delete = [r for r in _sel if not any(a in _paths for a in Path(r["path"]).parents)]
    _in_use = [r for r in to_delete if r["in_use"]]
    confirm_in = mo.ui.checkbox(label="I know this can't be undone")
    delete_btn = mo.ui.run_button(label=f"Delete {len(to_delete)} item(s)", kind="danger")
    mo.stop(not to_delete, mo.md("_Nothing selected._"))
    mo.vstack([
        mo.md(f"**{len(to_delete)}** item(s), **{human(sum(r['bytes'] for r in to_delete))}** under `{data_root}`."),
        mo.callout(mo.md("Still used by the latest run of: " + "; ".join(
            f"`{r['item']}` → {r['in_use']}" for r in _in_use)), kind="warn") if _in_use else mo.md(""),
        mo.hstack([confirm_in, delete_btn], justify="start", gap=1),
    ])
    return confirm_in, delete_btn, to_delete


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Deletes the selection when confirmed, logs it to `runs/cleanup.json` of each scene, and triggers a rescan.
    """)


@app.cell
def _(confirm_in, data_root, delete_btn, set_last, set_scan, to_delete):
    mo.stop(not delete_btn.value)
    mo.stop(not confirm_in.value, mo.callout(mo.md("Tick **I know this can't be undone** first."), kind="warn"))
    _done, _errors = [], []
    for _r in to_delete:
        try:
            delete_item(Path(_r["path"]), data_root)
            _done.append(_r)
        except Exception as e:
            _errors.append(f"`{_r['item']}`: {e}")
    for _scene in {r["scene"] for r in _done}:
        _runs = data_root / _scene / "runs"
        _runs.mkdir(exist_ok=True)
        _rec = dict(step="cleanup", time=time.strftime("%Y-%m-%d %H:%M:%S"), params={},
                    result=dict(deleted=[r["item"] for r in _done if r["scene"] == _scene],
                                freed_bytes=sum(r["bytes"] for r in _done if r["scene"] == _scene)))
        (_runs / "cleanup.json").write_text(json.dumps(_rec, indent=2))
        with open(_runs / "history.jsonl", "a") as _f:
            _f.write(json.dumps(_rec) + "\n")
    set_last(f"Deleted {len(_done)} item(s), freed ≈ {human(sum(r['bytes'] for r in _done))}: "
             + ", ".join(f"`{r['scene']}/{r['item']}`" for r in _done))
    set_scan(lambda n: n + 1)
    mo.callout(mo.md("  \n".join(_errors)), kind="danger") if _errors else mo.md("")


if __name__ == "__main__":
    app.run()
