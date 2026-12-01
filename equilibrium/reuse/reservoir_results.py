"""Layer-level physical comparison and a query-time certificate using linear witnesses."""
import csv
import gzip
import json
from datetime import datetime, timezone
from fractions import Fraction as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from compromise_verify import HERE, Q, UNIT, allocation
from continuum import ceil_units, curve, scalar_cap, deployment_scalars
from local import loads
from spe10 import PATH, reservoir

LIMIT=652200000  # 0.06522% in stored units


def feasible_lower(row, affine, certificate, beta):
    if affine['type']=='common':
        return 0
    selected=curve(list(map(F,certificate['load'])),beta)
    excess=F(0)
    for k,item in enumerate(affine['individual'],1):
        alternative=allocation(item['x'])
        load=sorted(loads(row['mass'],row['background'],alternative),reverse=True)
        den=Q*alternative['denominator']
        if beta*load[0]>=den:
            continue
        trial=sum(1/(1-beta*F(v,den)) for v in load[:k])
        excess=max(excess,(selected[k-1]-trial)/k)
    return -ceil_units(-excess)


def outcomes():
    with gzip.open(PATH,'rt') as f:
        panel=json.load(f)['rows']
    data=[]
    for row in panel:
        item=dict(layer=row['layer'],formation=row['rock'])
        if 'reason' in row:
            data.append(dict(**item,status='unresolved'))
            continue
        cert=row['certificate']
        lo=feasible_lower(row,row['affine'],cert,F(1,2))
        strong_floor=feasible_lower(row,row['affine'],cert,F(1))
        assert strong_floor<=cert['caps']['1']['profile']
        hi=cert['caps']['1/2']['profile']
        peak,deficit=deployment_scalars(row,row['affine'])
        assert ceil_units(deficit)<=row['linear'][1]
        direct=ceil_units(scalar_cap(peak,deficit,F(1,2)))
        endpoint=ceil_units(scalar_cap(peak,deficit,F(1)))
        assert hi<=direct and cert['caps']['1']['profile']<=endpoint
        assert lo<=row['actual'][1] and hi>=row['actual'][0] and lo<=hi
        data.append(dict(**item,status='within' if hi<=LIMIT else 'above' if lo>LIMIT else 'unresolved',
                         affine_floor=lo,all_strength_floor=strong_floor,two_scalar_half=direct,two_scalar_all=endpoint,half_cap=hi,strong_cap=cert['caps']['1']['profile'],
                         priced_lo=row['actual'][0],priced_hi=row['actual'][1],
                         optimal_lo=row['optimum']['bounds'][0],optimal_hi=row['optimum']['bounds'][1]))
    with (HERE/'reservoir-layers.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(next(r for r in data if 'half_cap' in r)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    return data


def figure(data):
    # Display the two central representative layers (lower median layer within each formation).
    raw=reservoir()[0,:,94:126,22:38]
    logperm=np.log10(raw)
    fig=plt.figure(figsize=(7,2.7),layout='constrained')
    grid=fig.add_gridspec(2,3,width_ratios=(1,.11,3.9))
    left=[fig.add_subplot(grid[i,0]) for i in (0,1)]
    for ax,layer,title in zip(left,(18,60),('Tarbert 18','Upper Ness 60')):
        im=ax.imshow(logperm[layer-1],cmap='cividis',vmin=logperm.min(),vmax=logperm.max(),
                     interpolation='nearest',aspect=.5)
        ax.set_title(title,fontsize=8,pad=2)
        ax.set(xticks=[],yticks=[])
    cb=fig.colorbar(im,cax=fig.add_subplot(grid[:,1]))
    cb.ax.tick_params(labelsize=7)
    cb.set_label('log$_{10}$ permeability (mD)',fontsize=8)
    ax=fig.add_subplot(grid[:,2])
    used=[x for x in data if 'half_cap' in x]
    layer=[x['layer'] for x in used]
    ax.axvspan(.5,35.5,color='#e9e4d7',alpha=.53)
    ax.axhline(LIMIT/1e10,color='#aa542e',ls='--',lw=1,label='Sandstone half-strength limit')
    ax.scatter(layer,[x['strong_cap']/1e10 for x in used],s=12,
               color='#72a5ad',label='All-strength certificate')
    ax.scatter(layer,[x['priced_lo']/1e10 for x in used],s=10,
               color='#243b63',label='Half-strength loss, lower bound')
    ax.set(xlim=(0,86),ylim=(-.013,.32),xlabel='Layer in original reservoir model',
           ylabel='Excess (% of nominal pressure)')
    ax.legend(loc='upper left',fontsize=7,frameon=False)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'reservoir.pdf',metadata={'CreationDate':datetime(2026,12,1,tzinfo=timezone.utc)})
    plt.close(fig)


if __name__=='__main__':
    rows=outcomes()
    for name in ('Tarbert','Upper Ness'):
        subset=[r for r in rows if r['formation']==name]
        print(name,{s:sum(r['status']==s for r in subset) for s in ('within','above','unresolved')})
    figure(rows)
