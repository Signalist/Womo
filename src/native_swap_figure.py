"""Plot the certified and census yields as the comparator changes its reads."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from native_swap_audit import DOMAINS, RESULT


def main():
    results=json.loads(RESULT.read_text())
    fig,axes=plt.subplots(1,3,figsize=(6.75,2.45),sharex=True,sharey=True)
    for ax,domain,title in zip(axes,DOMAINS,("Buoy weather","Shear flow","PlanetSWE")):
        row=results[domain]
        b=row["completion_budget"]
        d=np.arange(b+1)
        for key,style,color,label in (("group_totals","-","#103d52","Full-census ratio"),
                                      ("upper_totals","--","#a74b1a","Paid lower bound")):
            inside,outside=row[key]
            denom=np.minimum(np.minimum(b,inside+d),inside+outside)
            ax.plot(d/b,np.minimum(1,row["corrections"]/denom),style,color=color,lw=1.8,label=label)
        ax.set_title(title,fontsize=10)
        ax.set_xticks([0,.5,1],["0","0.5","1"])
        ax.set_xlim(0,1)
        ax.set_ylim(0,1.03)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Fraction of oracle yield",fontsize=9)
    fig.supxlabel("Fraction of proposed purchases the oracle may replace",y=.15,fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.08,right=.985,bottom=.36,top=.87,wspace=.22)
    fig.savefig(Path("results/icml/native_swap_curve.pdf"),metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()
