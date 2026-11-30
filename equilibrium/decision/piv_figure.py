"""Plot the complete measured frequency sweep using identical axes per operating point."""
from datetime import datetime,timezone
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'piv.json').read_text())
fig,axes=plt.subplots(2,5,figsize=(10.3,4.3),sharex=True,constrained_layout=True)
for ax,case in zip(axes.flat,data['choices']):
    cases=sorted((r for r in data['rows'] if r['re']==case['re']),key=lambda r:r['frequency'])
    f=[r['frequency'] for r in cases]
    en=np.array([[s['energy'] for s in r['segments']] for r in cases])
    en=en/en[0]
    for j,(label,color,style,mk) in enumerate([('Earlier','#9b4e13','--','s'),('Later','#1c648b','-','o')]):
        ax.plot(f,en[:,j],style+mk,color=color,ms=3,lw=1.2,label=label)
        pos=int(np.argmin(en[:,j]))
        ax.plot(f[pos],en[pos,j],marker='o',mfc='none',mec=color,ms=8)
    ax.axhline(1,color='.65',lw=.6)
    ax.set_title(f"Re {case['re']:,}",fontsize=10)
    ax.set_xticks([.5,.8,1.1,1.4])
    ax.tick_params(labelsize=8)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.16)
axes[0,0].legend(frameon=False,fontsize=8)
fig.supxlabel('Imposed frequency (Hz)',fontsize=10)
fig.supylabel('Transverse kinetic energy relative to 0.5 Hz in the same window',fontsize=9)
fig.savefig(HERE/'piv_frequency.pdf',metadata={'CreationDate':datetime(2026,11,30,tzinfo=timezone.utc)})
