"""Plot neural correction components and the complete episode-level interaction distribution."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from matched_control import OUT

COHORTS=[("fd","burgers","Burgers / FD"),("spectral","burgers","Burgers / Fourier"),
         ("fd","reaction","Reaction–diffusion / FD"),("spectral","reaction","Reaction–diffusion / Fourier")]


def components():
    d=pd.read_csv(OUT/"innovation_effects.csv").query("cohort=='fresh'")
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.9),sharey=True)
    for ax,contrast,title in zip(axes,("correction","reading"),
                                  ("Run correction with a self-reading","Replace self-reading with measurement")):
        for layout,offset,color,shape in (("locked",.12,"#176076","o"),("crossed",-.12,"#b54b21","s")):
            selected=d[(d.layout==layout)&(d.contrast==contrast)].set_index(["split","system"])
            v=selected.loc[[(s,p) for s,p,_ in COHORTS]]
            ax.errorbar(v.estimate,np.arange(4)[::-1]+offset,xerr=[v.estimate-v.lo,v.hi-v.estimate],
                        fmt=shape,color=color,label=layout.capitalize(),linewidth=1.4,capsize=2,markersize=4)
        ax.axvline(0,color="#41484c",lw=.8)
        ax.grid(axis="x",alpha=.14)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_title(title,fontsize=9)
        ax.set(xlim=(-4,20),xticks=[0,5,10,15,20],ylim=(-.45,3.45))
    axes[0].set_yticks(np.arange(4)[::-1],[l for _,_,l in COHORTS])
    fig.supxlabel("Reduction in executed cost (% of blind cost)",fontsize=9,y=.14)
    h,labels=axes[0].get_legend_handles_labels()
    fig.legend(h,labels,ncol=2,loc="lower center",frameon=False)
    fig.subplots_adjust(left=.25,right=.98,bottom=.31,top=.84,wspace=.11)
    fig.savefig(OUT/"innovation_components.pdf",bbox_inches="tight",metadata={"CreationDate":None})
    plt.close(fig)


def distribution():
    fig,axes=plt.subplots(1,2,figsize=(6.9,2.55),sharey=True)
    for ax,plant in zip(axes,("burgers","reaction")):
        for split,label,color,style in (("fd","FD","#176076","-"),("spectral","Fourier","#9c4c28","--")):
            d=pd.read_csv(OUT/f"matched_{split}.csv.gz")
            v=d[d.system==plant].pivot(index="id",columns=["layout","policy"],values="J")
            x=np.sort(v["locked","blind"]-v["locked","observed"]-v["crossed","blind"]+v["crossed","observed"])
            ax.step(x,np.arange(1,len(x)+1)/len(x),where="post",lw=1.5,color=color,label=label,ls=style)
        ax.axvline(0,lw=.7,color="#484d51")
        ax.set_xscale("symlog",linthresh=.002)
        ax.set_xticks([-.1,-.01,0,.01,.1,1],["−.1","−.01","0",".01",".1","1"])
        ax.set_xlim(-.22,2.6)
        ax.set_title("Burgers" if plant=="burgers" else "Reaction–diffusion",fontsize=10)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.14)
    axes[0].set_ylabel("Cumulative share")
    axes[1].legend(frameon=False,loc="lower right")
    fig.supxlabel("Paired interaction per physical episode (cost units)",fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT/"interaction_ecdf.pdf",bbox_inches="tight",metadata={"CreationDate":None})
    plt.close(fig)


if __name__=="__main__":
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42})
    components()
    distribution()
