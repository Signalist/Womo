"""Show zero-hit resolution and the cost of an adverse internal ranking."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import hypergeom
import numpy as np

from sparse_reserve import RESULT

ROOT = Path("results/icml")


def main():
    earlier = json.loads((ROOT/"ranked_reserve.json").read_text())["shear_flow"]
    observed = earlier["policies"]["prefix_derived"]
    h = observed["hits"][0]
    b = earlier["budget"]
    m = 3*b+observed["reserve"]
    sizes = np.arange(1,1301)
    lower,upper = np.zeros_like(sizes),np.full_like(sizes,m+1)
    while np.any(upper-lower>1):
        mid = (lower+upper)//2
        admissible = hypergeom.logpmf(0,m,mid,sizes)>-np.log(60)
        lower,upper = np.where(admissible,mid,lower),np.where(admissible,upper,mid)
    stress = json.loads(RESULT.read_text())["stress"]
    fig,(left,right) = plt.subplots(1,2,figsize=(6.8,2.55))
    blue,orange = "#16526a","#ac4c21"
    left.plot(sizes,100*h/np.minimum(b,h+lower),color=blue)
    left.scatter(observed["reserve"],100*observed["certificate"],s=20,color=orange,zorder=3)
    left.annotate("316 checks, 69.3%",(316,100*observed["certificate"]),xytext=(405,48),
                  arrowprops=dict(arrowstyle="-",color=orange),fontsize=8)
    left.set(xlabel="Additional reads with zero hits",ylabel="Certified oracle yield (%)",
             title="Fixed shear-flow core",ylim=(0,100))
    x=[r["errors"] for r in stress]
    for key,label,color in (("adaptive","Randomized lower ranks",blue),
                            ("ranked_dense","Deterministic prefix",orange)):
        right.plot(x,[100*(1-r[key]["mean_shortfall"]) for r in stress],marker="o",
                   markersize=3,color=color,label=label)
    right.set_xscale("log",base=2)
    right.set_xticks(x,[str(v) for v in x])
    right.set(xlabel="Errors in final proposal ranks",ylabel="Mean certified yield (%)",
              title="Adverse internal ordering",ylim=(0,50))
    right.legend(frameon=False,fontsize=8,loc="upper left")
    for ax in (left,right):
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.title.set_size(10)
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_size(9)
    fig.tight_layout(pad=.5,w_pad=1.6)
    fig.savefig(ROOT/"sparse_reserve_figure.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()
