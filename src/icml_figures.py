"""Draw the paired observation-value intervals used in the paper."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("results/icml")


def main():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.5), sharey=True)
    labels = ["Burgers · FD", "Burgers · Fourier", "Reaction–diffusion · FD", "Reaction–diffusion · Fourier"]
    keys = [("burgers","fd"),("burgers","spectral"),("reaction","fd"),("reaction","spectral")]
    for ax, source, title in zip(axes, ("physical", "neural"), ("Fitted physics", "Learned dynamics")):
        data = pd.read_csv(ROOT / f"{source}_effects.csv")
        data = data[data.model == source].set_index(["system","split","metric"])
        for metric, name, color, marker, offset in [
                ("feedback_locked_pct", "Locked history", "#176076", "o", .12),
                ("feedback_crossed_pct", "Crossed history", "#b54b21", "s", -.12)]:
            vals = data.loc[[(*key,metric) for key in keys]]
            y = np.arange(4)[::-1] + offset
            x = -vals.estimate.to_numpy()
            ax.errorbar(x,y,xerr=[x+vals.hi_family.to_numpy(), -vals.lo_family.to_numpy()-x],
                        fmt=marker, color=color, markersize=4, linewidth=1.4, capsize=2, label=name)
        ax.axvline(0, color="#6c7479", linewidth=.8)
        ax.set(xlim=(-1,17), ylim=(-.45,3.45), xticks=[0,5,10,15],title=title)
        ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_yticks(np.arange(4)[::-1], labels)
    fig.supxlabel("Reduction in executed cost with observation updates (%)", fontsize=9, y=.14)
    handles, texts = axes[0].get_legend_handles_labels()
    fig.legend(handles,texts,ncol=2,loc="lower center",frameon=False)
    fig.subplots_adjust(left=.26,right=.98,top=.85,bottom=.33,wspace=.16)
    fig.savefig(ROOT / "feedback_value.pdf", bbox_inches="tight", metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    main()
