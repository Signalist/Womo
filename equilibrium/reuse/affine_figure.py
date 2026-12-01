"""Plot a clipped optimum and the certified cost of revealing the pressure objective."""
import csv
from datetime import datetime, timezone
from fractions import Fraction as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from pressure_gap import HERE


def main():
    with (HERE/'reveal.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['assembly']=='digital'
                and (r['record'],r['location']) in {('24','41'),('39','44')}]
    assert len(rows)==2
    q,r=F(1,2),F(1,4)
    c=(q+r)/2
    assert 1/(1-(c+F(1,16))/2)-1/(1-c/2)==F(16,325)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(6.7,2.23))
    fig.subplots_adjust(left=.09,right=.98,bottom=.23,top=.83,wspace=.51)
    s=np.linspace(0,.5,161)
    ax.plot(s,np.clip(3/8-s,0,.25),color='#12675e',lw=2,label='Exact policy')
    ax.plot(s,.25-.5*s,color='#a85f20',ls='--',lw=1.65,label='Endpoint interpolation')
    for u in [.125,.375]:
        ax.vlines(u,min(.25-.5*u,np.clip(.375-u,0,.25)),max(.25-.5*u,np.clip(.375-u,0,.25)),
                  color='#444',lw=1)
    ax.set(xlim=(0,.5),ylim=(-.012,.27),xticks=[0,.125,.25,.375,.5],
           xticklabels=['0','⅛','¼','⅜','½'],yticks=[0,.125,.25],yticklabels=['0','⅛','¼'],
           xlabel='Local energy reply',ylabel='Allocated energy')
    ax.legend(loc='lower left',fontsize=7,frameon=False,handlelength=1.6)
    ax.set_title('Two-blockage construction',fontsize=10,loc='left')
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
    bx.set_title('Same read, two pressure objectives',fontsize=10,loc='left')
    for axis in (ax,bx):
        axis.spines[['right','top']].set_visible(False)
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_fontsize(9)
        axis.yaxis.label.set_fontsize(9)
    fig.savefig(HERE/'affine-reply.pdf',metadata={'CreationDate':datetime(2026,12,1,tzinfo=timezone.utc)})
    plt.close(fig)


if __name__=='__main__':
    main()
