"""Display the exact cost of unbiasedness for two representative singular spectra."""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from channel_spectrum import rank_three_biased, rank_three_exact
from spectrum_audit import OUT


def main():
    ratio=np.geomspace(.01,1,151)
    fig,ax=plt.subplots(figsize=(3.25,2.12),layout="constrained")
    for tail,color,label in [(False,"#216681",r"$(1,r,0)$"),(True,"#aa4d32",r"$(1,r,r)$")]:
        s=[np.array([1.,q,q if tail else 0.]) for q in ratio]
        cost=[rank_three_exact(v)/rank_three_biased(v)[0] for v in s]
        ax.loglog(ratio,cost,color=color,label=label,lw=1.8)
    ax.set_xlabel(r"Relative second singular value $r$")
    ax.set_ylabel("Unbiased / biased risk")
    ax.set_xticks([.01,.03,.1,.3,1.],labels=["0.01","0.03","0.1","0.3","1"])
    ax.set_yticks([2,5,10,30,100],labels=["2","5","10","30","100"])
    ax.grid(axis="y",alpha=.18)
    ax.legend(frameon=False,fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"bias_cost.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()
