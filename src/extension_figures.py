"""Render vector manuscript figures from the published episode and cell tables."""
from pathlib import Path
from datetime import datetime, timezone
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/extension")
TEAL, ORANGE, INK = "#006f73", "#be5529", "#212d36"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.labelcolor": INK, "text.color": INK})

def save(fig, stem):
    for ext in ("pdf", "png"):
        metadata = {"CreationDate": datetime(2026, 11, 30, tzinfo=timezone.utc)} if ext == "pdf" else {}
        fig.savefig(OUT / f"{stem}.{ext}", dpi=180, bbox_inches="tight", metadata=metadata)
    plt.close(fig)

def feedback():
    scores = pd.read_csv(OUT / "feedback_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.1), sharey=True, layout="constrained")
    for ax, (system, title) in zip(axes, [("burgers", "Burgers"), ("reaction", "Reaction–diffusion")]):
        ax.axhspan(-1, 1, color="#e7ecec", zorder=0)
        ax.axhline(0, color="#69757d", lw=.75)
        for split, label, color, marker, shift in [("test","Finite differences",TEAL,"o",-.045),
                                                 ("confirm","Fourier / RK4",ORANGE,"s",.045)]:
            d = scores[(scores.system == system) & (scores.split == split) & (scores.metric == "cost_pct")].sort_values("interval")
            ax.errorbar(np.arange(4)+shift, d.estimate, yerr=[d.estimate-d.lo, d.hi-d.estimate],
                        color=color, capsize=3, fmt=marker+"-", ms=5, lw=1.5, label=label)
        ax.set(xticks=range(4), xticklabels=["1","4","8","16"], xlabel="Steps between action revisions",
               title=title, xlim=(-.25,3.25), ylim=(-14,2))
        ax.grid(axis="y", alpha=.16)
    axes[0].set_ylabel("Change in mean executed cost (%)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    save(fig, "control_intervals")

def cells():
    data = pd.read_csv(OUT / "battery_cells.csv")
    data = data[(data.subset == "all") & data.method.isin(["tree_locked","tree_cross"])]
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.1), sharey=True, layout="constrained")
    for ax,(split,title) in zip(axes,[("room","Room temperature"),("hot","40 °C")]):
        d = data[data.split == split].pivot(index="cell",columns="method",values="mse_mV2").pow(.5)
        groups = data[data.split == split].groupby("cell").group.first()
        for j, (cell, row) in enumerate(d.iterrows()):
            color = TEAL if groups[cell] == groups.min() else ORANGE
            ax.plot([j,j], [row.tree_locked,row.tree_cross], color=color, lw=1.7, alpha=.8)
            ax.plot(j, row.tree_locked, marker="o", markerfacecolor="white", color=color, ms=5)
            ax.plot(j, row.tree_cross, marker="o", color=color, ms=5)
        ax.set(xticks=np.arange(len(d)), xticklabels=d.index, title=title, xlabel="Held-out cell")
        ax.tick_params(axis="x",labelrotation=35,labelsize=8)
        ax.grid(axis="y",alpha=.16)
    axes[0].set_ylabel("One-second voltage RMSE (mV)")
    axes[0].plot([],[],marker="o",linestyle="",mfc="white",color=INK,label="Both at rest")
    axes[0].plot([],[],marker="o",linestyle="",color=INK,label="Across unloading")
    axes[0].legend(frameon=False, fontsize=8,loc="upper left")
    save(fig, "measured_cells")

if __name__ == "__main__":
    feedback()
    cells()

