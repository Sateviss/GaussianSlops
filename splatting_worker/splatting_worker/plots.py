"""Plots for the Viewer node: python -m splatting_worker --plot <spec.json>

spec: {"out": <png path>, "panels": [{"title": str, "dtype": "float" | "int" | "bool", "file": <npz path>,
       "key": str, "component": index into the rows of an n × 3 vector Array (optional)}]}
Panels are stacked top to bottom, elements in order along x (one shared x axis when every panel has the same
number of elements, e.g. several Arrays on the same Video Frames). Numbers: a line. Yes/no: a green background
with a red line per false element.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BLUE, RED, TRUE_BG = "#4c78a8", "#e45756", "#c9e4c5"


def plot_panels(panels: list[tuple[str, str, np.ndarray]], out_png: Path) -> None:
    """panels: (title, dtype, values)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heights = [1.0 if dtype == "bool" else 2.0 for _t, dtype, _a in panels] or [1.0]
    same_n = len({len(a) for _t, _d, a in panels}) == 1
    fig, axes = plt.subplots(len(heights), 1, figsize=(12, 0.7 + 1.1 * sum(heights)), dpi=100, squeeze=False,
                             sharex=same_n, gridspec_kw=dict(height_ratios=heights))
    for ax, (title, dtype, a) in zip(axes[:, 0], panels):
        n = len(a)
        if n == 0:
            ax.set_title(f"{title}: empty", fontsize=10, loc="left")
            continue
        if dtype == "bool":
            # A strip with one green (true) or red (false) pixel per element, area-averaged down to the plot's
            # width: a run of false elements is solid red, a lone one a faint red tint, so red ∝ share of false.
            false = np.flatnonzero(~a)
            rgb = np.where(a[None, :, None], matplotlib.colors.to_rgb(TRUE_BG), matplotlib.colors.to_rgb(RED))
            ax.imshow(rgb, aspect="auto", extent=(-0.5, n - 0.5, 0, 1), interpolation="antialiased",
                      interpolation_stage="rgba")
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_title(f"{title}: {n - len(false)} true (green), {len(false)} false (red) of {n}",
                         fontsize=10, loc="left")
        else:
            ax.plot(np.arange(n), a, lw=0.6, color=BLUE)
            f = a[np.isfinite(a)]
            stats = f"min {f.min():.4g} · median {np.median(f):.4g} · max {f.max():.4g}" if len(f) else "no finite values"
            ax.set_title(f"{title}: {n} values, {stats}", fontsize=10, loc="left")
            ax.grid(alpha=0.3)
        ax.set_xlim(-0.5, n - 0.5)
        if same_n and ax is not axes[-1, 0]:
            ax.tick_params(labelbottom=False)
    axes[-1, 0].set_xlabel("element (in order)")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(".part.png")
    fig.savefig(tmp)
    plt.close(fig)
    tmp.replace(out_png)  # the add-on shows the file as soon as it exists


def main(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    files: dict = {}
    panels = []
    for p in spec["panels"]:
        if p["file"] not in files:
            with np.load(p["file"]) as z:
                files[p["file"]] = {k: z[k] for k in z.files}
        a = files[p["file"]][p.get("key", "values")]
        if "component" in p:  # one component of a vector Array (n × 3)
            a = a[:, p["component"]]
        panels.append((p["title"], p["dtype"], a.astype(bool) if p["dtype"] == "bool" else a.astype(np.float64)))
    plot_panels(panels, Path(spec["out"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
