"""Mean paid solves across nested spatial resolutions; bands are paired case intervals."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--input',type=Path,default=here/'statistics.json')
parser.add_argument('--output',type=Path,default=here.parent/'submission'/'resolution.png')
args=parser.parse_args()
data=json.loads(args.input.read_text())
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5})
fig,ax=plt.subplots(figsize=(3.32,2.03),layout='constrained')
levels=['1','4','16','48','144','full']
x=np.arange(len(levels))
for sched,color,marker,name in [('prefix','#9d431d','o','Same fixed order'),
                               ('upper','#00676f','s','Largest upper bound')]:
    measures=data['fixed']['schedulers'][sched]
    mean,lo,hi=np.array([measures[g]['factors'] for g in levels]).T
    ax.plot(x,mean,marker=marker,color=color,markersize=3.4,lw=1.3,label=name)
    ax.fill_between(x,lo,hi,color=color,alpha=.12,linewidth=0)
ax.spines[['right','top']].set_visible(False)
ax.set_xticks(x,['1','4','16','48','144','288'])
ax.set(xlabel='Energy sums returned per solve',ylabel='Mean factorizations',ylim=(0,38),yticks=[0,10,20,30])
ax.legend(loc='lower left',frameon=False,fontsize=7)
fig.savefig(args.output,dpi=400)
