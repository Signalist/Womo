import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype']=42
from propose import problem
from qualify import field,intervals,coercivity
from holdout import ROOT,lift
seed=82000
data=json.loads((ROOT/f'{seed}.json').read_text())
z=np.load(ROOT/f'{seed}.npz')
row=next((r for r in data['generators']['galerkin'] if r['checks']['transport']['accept']),data['generators']['galerkin'][-1])
key='galerkin'+str(row['step'])
rho=z[key]
true=z['values_'+key]
c,s,k=problem(24,seed,'iid')
base=1e-9+(1-1e-9)*lift(rho)**3
young=base*c.maps
inv=1/young
scale=np.sqrt(np.max(inv,axis=1)/coercivity(c))
l,h=intervals(field(c,young[row['order'][0]]),young,inv,scale,'transport')
order=np.argsort(true)
fig,ax=plt.subplots(1,2,figsize=(8.3,2.75),layout='constrained',gridspec_kw={'width_ratios':[1,1.28]})
im=ax[0].imshow(rho.reshape(12,24),origin='lower',extent=[0,2,0,1],vmin=0,vmax=1,cmap='Greys',interpolation='nearest')
ax[0].plot([0,0],[0,s],lw=4,c='#2b7790')
ax[0].set(xlabel='Horizontal coordinate',ylabel='Vertical coordinate',title=f'Graded design, update {row["step"]}')
fig.colorbar(im,ax=ax[0],orientation='horizontal',shrink=.72,pad=.17,label='Physical density')
ax[1].fill_between(np.arange(len(true)),l[order],h[order],color='#99d0cf',label='One-field interval')
ax[1].plot(true[order],'.',c='#184960',ms=3,label='Independent FE value')
ax[1].set(xlabel='Catalogue rank by true compliance',ylabel='Compliance',title='Information from one fine solve')
ax[1].legend(fontsize=7)
for a in ax:a.spines[['top','right']].set_visible(False)
fig.savefig('equilibrium/reports/example.pdf',bbox_inches='tight')
