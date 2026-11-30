"""Absolute deployed performance and marginal measurement benefits on paired flow units."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wake_stats import OUT


def comparison(data,first,second,model):
    best,other=[data.xs(name,level=model) for name in (first,second)]
    return other.observed-best.observed, best.reading-other.reading


def plot():
    w=pd.read_csv(OUT/"wake_conditions.csv").query("metric=='rmse'").set_index(["re","model"])
    wake=comparison(w,"finetune","numerical","model")
    b=pd.read_csv(OUT/"buoyancy_trajectories.csv")
    b["error"]=np.sqrt((b.sse_u+b.sse_v)/b.energy)
    wide=b.pivot(index=["log_ra","trajectory","model"],columns="policy",values="error")
    wide["reading"]=wide.self-wide.observed
    conv=comparison(wide,"UNetClassic","FNO","model")
    h=pd.read_csv(OUT/"hydro_starts.csv").groupby(["pair","actor","arm"]).cost.mean().unstack()
    h["reading"]=h.donor-h.observed
    hydro=comparison(h,"gppo","ppo","actor")
    with plt.rc_context({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,
                          "pdf.fonttype":42,"pdf.compression":6}):
        fig,axes=plt.subplots(1,3,figsize=(7.05,2.62))
        for ax,(x,y),title,unit,color in zip(axes,[wake,conv,hydro],
                 ["Cylinder wake","Thermal convection","Kolmogorov control"],
                 ["RMSE","Relative velocity error","Native cost"],
                 ["#206891","#3c7963","#9c582e"]):
            ax.axhline(0,c="0.52",lw=.7)
            ax.scatter(x,y,s=18,alpha=.75,color=color,edgecolors="white",linewidths=.35)
            ax.scatter(x.mean(),y.mean(),marker="D",s=36,facecolors="white",edgecolors="black",linewidths=1.0,zorder=4)
            ax.set_title(title,loc="left",fontweight="bold",fontsize=9)
            ax.set_xlabel(unit)
            ax.ticklabel_format(axis="both",style="plain",useOffset=False)
            ax.tick_params(labelsize=7)
            ax.grid(axis="y",linestyle=":",alpha=.3)
        axes[0].set_ylabel("Reading-benefit difference")
        fig.subplots_adjust(left=.11,right=.99,bottom=.26,top=.86,wspace=.48)
        fig.savefig(OUT/"flow_rankings.pdf",metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__=="__main__":
    plot()
