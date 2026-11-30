"""Show held-out model choice and realized operating-point regret at the independent Reynolds numbers."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from selection_rules import check_lock, condition_means, inputs, scores
from wake_stats import OUT


def paired_lines(ax, table, labels, ylabel, title):
    x=np.arange(len(labels))
    values=table.to_numpy(dtype=float)*1000
    for row in values:
        ax.plot(x,row,color="#8d9ba6",alpha=.55,lw=.75,marker=".",ms=3)
    ax.plot(x,values.mean(axis=0),color="#174e65",lw=2,marker="D",ms=4,label="Mean across Re")
    ax.set_xticks(x,labels,fontsize=8)
    ax.set_ylabel(ylabel,fontsize=8)
    ax.set_title(title,loc="left",fontsize=10,fontweight="bold")
    ax.grid(axis="y",color="#d8dfe2",linewidth=.45)
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(axis="y",labelsize=8)
    ax.margins(x=.09)
    ax.set_ylim(bottom=min(0,ax.get_ylim()[0]))


def main():
    fig,axes=plt.subplots(1,3,figsize=(8.2,2.65),layout="constrained")
    names=["absolute_gain","fractional_gain","absolute_error","choose_restart"]
    lock=check_lock("foil")["global"]
    foil=condition_means(scores(pd.read_csv(inputs("foil","test")),False))
    table=pd.DataFrame({k:foil.loc[tuple(lock[k])] for k in names})
    paired_lines(axes[0],table,["Abs.\ngain","Frac.\ngain","Update\nerror","Best\nB/O"],
                 "Hidden velocity MSE (×10³)","a   Held-out foil")
    names=["absolute_gain","absolute_error","low_frequency"]
    for ax,(file,title) in zip(axes[1:],(("forcing_menu_decisions.csv","b   Cylinder, 25 ms"),
                                         ("forcing_duration_decisions.csv","c   New blocks, 2 s"))):
        data=pd.read_csv(OUT/file)
        if "frames" in data:data=data[data.frames==400]
        cases=data.pivot_table(index="re",columns="rule",values="regret")[names]
        paired_lines(ax,cases,["Gain","Error","0.5 Hz"],"Excess measured v² (×10³)",title)
    axes[0].legend(frameon=False,fontsize=7)
    fig.savefig(OUT/"selection_outcomes.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":main()
