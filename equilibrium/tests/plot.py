from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype']=42
d=json.loads(Path('equilibrium/results/analysis.json').read_text())
out=Path('equilibrium/reports')
fig,axes=plt.subplots(1,3,figsize=(11.4,3.35),layout='constrained')
for ax,unit,title in zip(axes,['seconds','fine_factors'],['Single-core elapsed time (s)','Fine factorizations']):
    for m,label,col in [('direct','Ordered direct','#475569'),('single','One fresh field + history','#cc6644'),('transport','Field feedback','#087787')]:
        y=[r for r in d['curves'] if r['gen']=='galerkin' and r['method']==m and r['unit']==unit]
        ax.plot([r['budget'] for r in y],[r['success']/128 for r in y],marker='o',ms=3,label=label,c=col)
    ax.set(xlabel=title,ylabel='Verified success rate',ylim=(-.03,1.03))
    if unit=='fine_factors':
        ax.set_xscale('log',base=2)
    ax.grid(alpha=.18)
ax=axes[-1]
names=['full','history','static','transport']
v=[d['exact'][m]['solves'][0] for m in names]
bars=ax.barh(range(4),v,color=['#475569','#8b91a0','#cc6644','#087787'])
ax.set_yticks(range(4),['Enumeration','Frozen history','Frozen nominal','Field feedback'])
ax.invert_yaxis()
ax.bar_label(bars,fmt='%.0f',padding=3)
ax.set(xlabel='Coarse factorizations / 16 updates',xlim=(0,max(v)*1.17))
axes[0].legend(fontsize=7,loc='lower right')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
fig.savefig(out/'outcomes.pdf',bbox_inches='tight')
fig.savefig(out/'outcomes.png',dpi=160,bbox_inches='tight')
