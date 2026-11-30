from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from inputs import HERE

s=json.loads((HERE/'observations.json').read_text())['control']
fig,axes=plt.subplots(1,3,figsize=(8.3,2.65),sharey=True,layout='constrained')
for ax,re in zip(axes,(1781,8062,9843)):
    curves=[r for r in s if r['re']==re]
    freq=[r['hz'] for r in curves]
    for col,marker,color,label in [(0,'o','#345889','Selection interval'),(1,'s','#b24f20','Later interval')]:
        e=np.array([r['intervals'][col]['energy'] for r in curves])
        ax.plot(freq,e/e[0],marker=marker,label=label,color=color,lw=1.7,ms=5)
    ax.set_title(f'Re = {re:,}',fontsize=11)
    ax.set_xticks(freq,[f'{x:.1f}' for x in freq])
    ax.grid(axis='y',alpha=.25)
    ax.spines[['right','top']].set_visible(False)
    ax.set_xlabel('Vibration frequency (Hz)')
axes[0].set_ylabel('Transverse kinetic energy\nrelative to lowest frequency')
axes[0].legend(frameon=False,fontsize=8)
fig.savefig(HERE/'frequency.png',dpi=180,bbox_inches='tight')
