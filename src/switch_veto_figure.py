"""Plot the test-set forecast opportunity as the required current share increases."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from switch_veto import RESULTS

if __name__ == "__main__":
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"font.family":"DejaVu Sans",
                         "axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(1,2,figsize=(6.65,2.62),sharey=True)
    for ax,name,title in zip(axes,("burgers","reaction"),("Burgers","Reaction–diffusion")):
        data = json.loads((RESULTS/f"switch_veto_{name}.json").read_text())
        bounds = json.loads((RESULTS/f"switch_veto_{name}_integer.json").read_text())
        for mode,color,marker in (("realized","#7e4b27","s"),("robust","#145e80","o")):
            curve = [100*bounds[str(s)][mode]["relative_reduction"][0] for s in (50,75,90)]
            ax.plot((50,75,90),curve,marker=marker,markersize=4,color=color,lw=1)
        row = data["compared_with"]["always"]
        y = 100*row["relative_reduction"]
        lo,hi = (100*v for v in row["interval"])
        ax.errorbar(90,y,yerr=[[y-lo],[hi-y]],fmt="D",color="#242424",ms=4,capsize=3)
        ax.axhline(0,lw=.6,color="#999999")
        ax.set(title=title,xlim=(46,94),xticks=(50,75,90),ylim=(-2.6,3.15),
               xlabel="Required current gain (%)")
    axes[0].set_ylabel("Later MSE reduction (%)")
    legend = [Line2D([],[],marker=m,color=c,lw=w,ms=4,label=l) for m,c,w,l in
              (("s","#7e4b27",1,"Known current outcomes"),("o","#145e80",1,"Paid readings"),
               ("D","#242424",0,"Deployed veto"))]
    fig.legend(handles=legend,loc="upper center",ncol=3,frameon=False,fontsize=8,columnspacing=1.3)
    fig.subplots_adjust(left=.1,right=.98,top=.74,bottom=.19,wspace=.14)
    fig.savefig(RESULTS/"switch_veto_frontier.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
