"""Render the nominal flow profiles used to choose and evaluate inlet meters."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from saigup_inlet import ROOT, read_source, strip
from saigup_layout_transfer import PRICE_LAYERS, STARTS, flow


def render(archive, output):
    specs = json.loads((ROOT / "saigup-priced-lock.json").read_text())
    profiles = {s: [] for s in STARTS}
    donors = {}
    for layer in (10, *PRICE_LAYERS):
        data = read_source(archive, layer)
        for start in STARTS:
            _, q = flow(strip(*data, start))
            if layer == 10:
                donors[start] = q
            else:
                profiles[start].append(q)
    with plt.rc_context(
        {"font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig, axes = plt.subplots(2, 2, figsize=(6.65, 3.35), sharey=True)
        top = 1.06 * max(len(donors[start]) * np.max(profiles[start]) for start in STARTS)
        for panel, (ax, start) in enumerate(zip(axes.flat, STARTS, strict=True)):
            donor = donors[start]
            m = len(donor)
            ranks = np.arange(1, m + 1)
            field = np.asarray(profiles[start]) * m
            low, high = field.min(axis=0), field.max(axis=0)
            group_plans = [s["rules"]["priced-mixed"]["groups"] for s in specs if s["start"] == start]
            assert all(plan == group_plans[0] for plan in group_plans)
            ax.fill_between(ranks, low, high, color="#ccd8de", lw=0)
            ax.plot(ranks, m * donor, color="#1c5368", lw=1.15)
            for group in group_plans[0]:
                if len(group) == 1:
                    ax.plot(group[0] + 1, -0.42, "o", markersize=3.3, color="#222222")
                else:
                    ax.plot(np.array(group) + 1, [-0.42] * 2, "|-", lw=1.4, color="#ad4518", markersize=4)
            ax.set_title(f"Strip {panel+1}   ({m} inlets)", loc="left", fontsize=9, pad=2)
            ax.set_xlim(0.15, m + 0.85)
            ax.set_ylim(-0.7, top)
            ax.tick_params(labelsize=7.5, length=2.5)
        fig.supylabel("Inlet flow / equal-share flow", fontsize=9, x=0.01)
        fig.supxlabel("Inlet rank", fontsize=9, y=0.085)
        handles = [
            Line2D([], [], color="#1c5368", label="Donor flow"),
            Patch(color="#ccd8de", label="Held-out range"),
            Line2D([], [], marker="o", markersize=4, color="#222222", ls="", label="Single port"),
            Line2D([], [], marker="|", lw=1.4, color="#ad4518", label="Port pair"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.22, top=0.94, hspace=0.44, wspace=0.17)
        fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "saigup-layout-profiles.pdf")
    args = p.parse_args()
    render(args.archive, args.output)
