"""Geometry and participant-level verification risk of one fixed scalar channel."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def figure():
    out = Path("results/icml")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.75), layout="constrained")
    physical, panel = axes
    total = 3.
    c = np.sqrt(2/(2*total))
    for q, prob, color in [(np.array([1.,0.]),.5,"#335e89"),(np.array([c,np.sqrt(1-c*c)]),.25,"#287659"),(np.array([c,-np.sqrt(1-c*c)]),.25,"#aa5135")]:
        physical.plot([-q[0],q[0]],[-q[1],q[1]],color=color,lw=2.3)
        physical.annotate(f"{prob:.0%}", q, xytext=(4,-2),textcoords="offset points",fontsize=9,color=color)
    physical.scatter([0.],[0.],color="black",s=11,zorder=4)
    physical.set(aspect="equal",xlim=(-1.25,1.5),ylim=(-1.13,1.13),xlabel="First singular direction",ylabel="Second singular direction",title="One axis per window")
    physical.set_xticks([-1,0,1]);physical.set_yticks([-1,0,1])
    hapt = pd.read_csv(out/"imu_subjects.csv")
    pamap = pd.read_csv(out/"imu_transfer_subjects.csv").groupby(["subject","design"],as_index=False).mse.mean()
    for i,(df,label) in enumerate(((hapt,"HAPT"),(pamap,"PAMAP2"))):
        d = df.pivot(index="subject",columns="design",values="mse")
        ratio = np.sqrt(d.three/d.oblique).sort_values()
        y = i+np.linspace(-.13,.13,len(d))
        panel.scatter(ratio,y,s=23,color="#748c9d",alpha=.8)
        pooled = np.sqrt(d.three.mean()/d.oblique.mean())
        panel.scatter([pooled],[i],color="#932f27",marker="D",s=38,zorder=4,label="Pooled RMSE ratio" if i==0 else None)
    panel.axvline(1,color="#45535c",lw=1,ls="--")
    panel.set(yticks=[0,1],yticklabels=["HAPT","PAMAP2"],ylim=(-.45,1.4),xlabel="Three-direction RMSE / oblique RMSE", title="Equal scalar budget")
    panel.legend(frameon=False,fontsize=8,loc="upper right")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"channel_geometry.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    figure()
