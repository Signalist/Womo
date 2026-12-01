"""Show the arbitrary-rank sharpness condition and a three-dimensional noise tradeoff."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path("results/icml")


def main():
    d=pd.read_csv(OUT/"acoustic_windows.csv.gz")
    d=d[(d.cell==11)&(d.design=="native_minimax")]
    oracle=pd.read_csv(OUT/"spectrum_conic.csv").query("problem=='noise-constrained'")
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
    a,b,m=1.,.2,2
    theta=np.linspace(np.arctan(1/np.sqrt(m)),np.pi/4,160)
    risk=2*a*b/(1+np.sin(2*theta)/np.sqrt(m))
    baseline=(a+m*b)**2
    noise=baseline+risk*(np.cos(theta)-np.sqrt(m)*np.sin(theta))**2
    scale=1e2/baseline
    right.plot((noise-baseline)*scale,risk,color="#216c58",lw=2,label="Analytic frontier")
    right.scatter((oracle.noise_bound-baseline)*scale,oracle.numerical,color="#983d30",marker="D",s=16,label="Independent optimization")
    right.set(xlabel="Excess white-noise coefficient (%)",ylabel="Worst residual variance",title=r"Singular values $(1,0.2,0.2)$")
    right.legend(fontsize=7,frameon=False,loc="upper right")
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"spectrum_regimes.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__": main()
