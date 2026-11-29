"""Render the independent replication, paired on the numerical environment seed."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
fig,axes=plt.subplots(1,3,figsize=(10.2,3.35),sharey=True,constrained_layout=True)
for ax,(beta,title) in zip(axes,[(0,'Second-order truth'),(.0008,'Fourth-order truth'),(.006,'Cubic modal damping')]):
    for count,color in [(2,'#195f91'),(3,'#a54b24')]:
        rows=list(csv.DictReader((root/f'replication_{count}'/'rows.csv').open()))
        diffs=[];intervals=[]
        for n in (32,64,128):
            def errors(policy):
                return {int(r['seed']):float(r['error']) for r in rows if r['method']==policy and int(r['n'])==n and float(r['beta'])==beta}
            d=errors('d_opt');s=errors('sobol')
            paired=np.array([100*(d[i]-s[i]) for i in d])
            diffs.append(paired.mean())
            intervals.append(np.quantile(np.random.default_rng(32711).choice(paired,(4000,len(paired))).mean(1),[.025,.975]))
        grid=np.arange(3)+(count-2.5)*.10
        ax.errorbar(grid,diffs,yerr=np.abs(np.array(intervals).T-diffs),fmt='o-',lw=1.7,capsize=3,color=color,label=f'{count} fitted terms')
    ax.axhline(0,color='#5a5a5a',ls='--',lw=1)
    ax.set(xticks=range(3),xticklabels=[32,64,128],xlabel='Solver queries',title=title)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('D-optimal minus Sobol error\n(percentage points)')
axes[-1].legend(frameon=False,loc='lower right',fontsize=8)
fig.savefig(root/'query_comparison.png',dpi=195)
