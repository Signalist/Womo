"""Plot a clipped optimum and the certified cost of revealing the pressure objective."""
import csv
import gzip
import json
from fractions import Fraction as F
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from pressure_gap import HERE
from reveal_example import verify
from pair_rule import Record, canonical, tube
from pair_transfer import TOL


def main():
    with (HERE/'reveal.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['assembly']=='digital'
                and (r['record'],r['location']) in {('24','41'),('39','44')}]
    assert len(rows)==2
    verify()
    with gzip.open(HERE/'pair-transfer.json.gz','rt') as stream:
        archive=json.load(stream)
    data=archive['rows'][1]['assemblies']['flow']
    rock=Record(tuple(map(F,data['left'])),tuple(map(F,data['right'])),F(data['capacity']))
    fig,(ax,mx,bx)=plt.subplots(1,3,figsize=(7.05,2.14),gridspec_kw={'width_ratios':[1,1,1.3]})
    fig.subplots_adjust(left=.07,right=.995,bottom=.25,top=.85,wspace=.46)
    for axis,record,label,policy in [(ax,canonical(),'Parallel network',archive['canonical'][-1]),
                                     (mx,rock,'Doddington, plane 1',None)]:
        replies=[F(i,200) for i in range(201)]
        low,high=[],[]
        for t in replies:
            strips=[tube(record,t,k,TOL,False) for k in (1,2)]
            low.append(float(max(v[0] for v in strips)/record.capacity))
            high.append(float(min(v[1] for v in strips)/record.capacity))
        x=np.array(replies,float)
        axis.fill_between(x,low,high,color='#c4def0',label='Allowed for both')
        if policy is None:
            y=[float(record.balance(t)/record.capacity) for t in replies]
            axis.plot(x,y,color='#344153',lw=1.65,label='Three pieces')
        else:
            nodes=list(map(F,policy['knots']))
            vals=[F(v)/record.capacity for v in policy['values']]
            axis.plot(list(map(float,nodes)),list(map(float,vals)),color='#12675e',lw=1.65,label='Two pieces')
        axis.set(xlim=(0,1),ylim=(-.04,1.04),xticks=[0,.5,1],yticks=[0,.5,1],
                 xlabel='Fraction of read region')
        axis.set_title(label,fontsize=8.5,loc='left')
        axis.legend(loc='lower left',fontsize=6,frameon=False,handlelength=1.2,borderaxespad=.1)
    ax.set_ylabel('Allocation fraction')
    for position,row in enumerate(sorted(rows,key=lambda r:int(r['record']),reverse=True)):
        for series,offset,color,label in [
            (('tail1','tail2'),.15,'#12675e','Tail revealed'),
            (('shared',),-.15,'#6c4489','Tail hidden')
        ]:
            lo,hi = [max(int(row[key+'_'+side]) for key in series)/1e10 for side in ('lo','hi')]
            y = position+offset
            bx.plot([lo,hi],[y,y],color=color,lw=2.4,label=label if position==0 else None)
            bx.vlines([lo,hi],y-.055,y+.055,color=color,lw=1.2)
    bx.vlines(.06522,-.46,1.36,color='#a85f20',ls='--',lw=1,label='Tolerance')
    bx.set(xlabel='Worst excess (% nominal)',ylim=(-.46,1.84),xlim=(0,.224),
           yticks=[0,1],yticklabels=['Layer 39','Layer 24'],xticks=[0,.05,.10,.15,.20])
    bx.legend(loc='upper left',frameon=False,fontsize=7,handlelength=1.1,ncol=2,
              columnspacing=.65,borderaxespad=.15)
    bx.set_title('Reservoir affine rules',fontsize=8.5,loc='left')
    for axis in (ax,mx,bx):
        axis.spines[['right','top']].set_visible(False)
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_fontsize(8)
        axis.yaxis.label.set_fontsize(8)
    fig.savefig(HERE/'affine-reply.pdf',metadata={'CreationDate':datetime(2026,12,1,tzinfo=timezone.utc)})
    plt.close(fig)


if __name__=='__main__':
    main()
