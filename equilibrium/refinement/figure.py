"""Empirical distributions of prospective and realized extra queries."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
rows=json.loads((here/'test_states.json').read_text())
panels=json.loads((here/'panel_budgets.json').read_text())
fixed=[(w['unconditional'],w['extra']) for r in rows if (w:=r['checks']['field_width'])['unconditional']>0]
port=[(q['budget'],len(q['seen'])) for r in panels for q in r['goals'] if q['budget']>0]
fig,axes=plt.subplots(1,2,figsize=(6.25,2.5),sharey=True,layout='constrained')
for ax,data,n,title in zip(axes,(fixed,port),(48,96),('New designs (104)','Port goals (149)')):
    for vals,color,label in zip(np.array(data).T,('#b24c18','#155e70'),('Initial upper bound','Actual queries')):
        x=np.arange(n+1)
        ax.step(x,[np.mean(vals<=v) for v in x],where='post',color=color,lw=1.8,label=label)
    ax.set(title=title,xlabel='Additional solves',xlim=(0,n),ylim=(0,1.025))
    ax.set_xticks([0,n//4,n//2,3*n//4,n])
    ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('Fraction at or below')
axes[1].legend(frameon=False,fontsize=9,loc='lower right')
fig.savefig(here.parent/'submission'/'query-budgets.png',dpi=400)
