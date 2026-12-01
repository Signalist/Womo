"""Plot the clipped policy and the critical reservoir read and both mapped-site controls."""
import csv
from datetime import datetime, timezone
from fractions import Fraction as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from pressure_gap import HERE


def main():
    with (HERE/'affine-panel.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['assembly']=='digital']
    selected={}
    for name in ('Layer 39','Herten','Descalvado'):
        if name=='Layer 39':
            group=[r for r in rows if r['panel']=='reservoir' and r['record']=='39']
        else:
            group=[r for r in rows if r['source']==name]
        selected[name]=min(int(r['half_lower']) for r in group)/1e10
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
    bx.bar([str(k) for k in selected],selected.values(),color='#357a71',width=.55)
    bx.axhline(.06522,color='#a85f20',ls='--',lw=1.3)
    bx.legend([plt.Line2D([0],[0],color='#a85f20',ls='--')],['Tolerance'],loc='upper left',
              frameon=False,fontsize=7,handlelength=1.6)
    bx.set(ylabel='Affine lower bound (% nominal)',ylim=(0,max(selected.values())*1.23))
    bx.set_title('Half-strength blockage',fontsize=10,loc='left')
    for axis in (ax,bx):
        axis.spines[['right','top']].set_visible(False)
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_fontsize(9)
        axis.yaxis.label.set_fontsize(9)
    fig.savefig(HERE/'affine-reply.pdf',metadata={'CreationDate':datetime(2026,12,1,tzinfo=timezone.utc)})
    plt.close(fig)


if __name__=='__main__':
    main()
