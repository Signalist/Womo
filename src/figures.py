from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT=Path('results')
rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':190})
fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
ax=axes[0]
t=np.arange(16)
for j,bank in enumerate([t%2,((t+1)//2)%2]):
    for k in (0,1):
        subset=t[bank==k]
        ax.scatter(subset,np.full(len(subset),1-j),s=44,marker='s',color=['#285e87','#d7903c'][k],
                   label=f'Bank {"AB"[k]}' if j==0 else None)
ax.set(yticks=[0,1],yticklabels=['Crossed','Locked'],xlabel='Prefix observation index',ylim=(-.55,1.65),title='Same bank counts')
ax.legend(frameon=False,ncol=2,loc='upper center',fontsize=8)
df=pd.read_csv(ROOT/'paired.csv')
s=df[(df.split=='confirm')&(df.method=='joint')&(df.metric=='initial_gain')&(df.h==4)].set_index('system')
ax=axes[1]
for j,col in enumerate(('locked','crossed')):
    ax.bar(np.arange(2)+.32*j,s.loc[['burgers','reaction'],col],width=.31,color=['#516472','#29847b'][j],label=col.capitalize())
ax.set(xticks=[.16,1.16],xticklabels=['Burgers','Reaction–diffusion'],ylabel='Mean absolute gain error',title='Gain estimate at frame 15')
ax.set_ylim(0,.37)
ax.legend(frameon=False,fontsize=8,loc='upper center',ncol=2)
df=pd.read_csv(ROOT/'branch_paired.csv')
d=df[(df.split=='branch2')&(df.metric=='absolute')&(df.h==16)]
ax=axes[2]
for j,c in enumerate(('alternate','sustain')):
    rows=d[d.command==c].set_index('system').loc[['burgers','reaction']]
    dx=np.array([0,1])+.14*j
    ax.errorbar(dx,rows.delta,yerr=np.stack([rows.delta-rows.lo,rows.hi-rows.delta]),label=c.capitalize(),
                fmt='o',color=['#516472','#29847b'][j],capsize=4)
ax.axhline(0,color='#888',lw=1)
ax.set(xticks=[.07,1.07],xticklabels=['Burgers','Reaction–diffusion'],ylabel='Crossed − locked hidden-field MSE',title='16-step forecasts, spectral solver')
ax.legend(frameon=False,fontsize=8,loc='lower right')
fig.savefig(ROOT/'history_future.png');fig.savefig(ROOT/'history_future.pdf')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
for ax,s in zip(axes,['burgers','reaction']):
    for m,color in [('gru','#285e87'),('context','#d7903c'),('hip','#29847b')]:
        paths=sorted(Path('runs').glob(s+'_'+m+'_*/curve.csv'))
        curves=[pd.read_csv(p) for p in paths]
        if len(curves)==5 and all(len(c)==100 for c in curves):
            y=np.stack([c.val_mse for c in curves])
            ax.plot(curves[0].epoch,y.mean(0),color=color,label=m)
            ax.fill_between(curves[0].epoch,y.min(0),y.max(0),color=color,alpha=.12)
    ax.set(yscale='log',xlabel='Epoch',ylabel='Validation field MSE',title=s.capitalize())
    ax.legend(frameon=False)
fig.savefig(ROOT/'validation.png');plt.close(fig)
