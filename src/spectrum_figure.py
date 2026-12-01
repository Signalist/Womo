"""Show the arbitrary-rank sharpness condition and a rank-two directional-noise tradeoff."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path("results/icml")


def main():
    d=pd.read_csv(OUT/"acoustic_windows.csv.gz")
    d=d[(d.cell==11)&(d.design=="native_minimax")]
    fig,(left,right)=plt.subplots(1,2,figsize=(8.4,2.75),layout="constrained")
    extent=max(.8,float((d.s2/d.s1).max())*1.03)
    x=np.linspace(0,extent,100)
    left.fill_between(x,0,x/2,color="#d6e8df",alpha=.8)
    left.plot(x,x/2,color="#25704b",lw=1.2)
    left.plot(x,x,color="#b4b6b7",lw=.7)
    for keep,color,label in ((True,"#2c6a50","Bound attained"),(False,"#995334","Strictly above bound")):
        part=d[d.certified==keep]
        left.scatter(part.s2/part.s1,part.s3/part.s1,s=15,color=color,label=label)
    left.set(xlim=(0,extent),ylim=(0,max(.55,1.12*(d.s3/d.s1).max())),xlabel=r"$s_2/s_1$",ylabel=r"$s_3/s_1$",title="51 issued acoustic forecast contrasts")
    left.legend(fontsize=7,loc="upper left",frameon=False)
    rho, lo, hi = .5, 1., 4.
    z = np.linspace(1, np.sqrt(hi / lo), 160)
    excess = rho * (lo * z + hi / z - 2 * np.sqrt(lo * hi))
    residual = rho * (z + 1 / z) / 2
    right.plot(excess, residual, color="#216c58", lw=2, label="Three settings")
    right.plot(excess, 2 * residual, color="#983d30", lw=2, ls="--", label="Two settings")
    right.set(xlabel="Noise coefficient above minimum", ylabel="Worst residual variance",
              title="Rank two with unequal noise")
    right.legend(fontsize=7, frameon=False, loc="center right")
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"spectrum_regimes.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__": main()
