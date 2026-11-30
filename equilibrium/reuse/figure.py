"""Draw the compromise curve beside all specimen-level section measurements."""
from datetime import datetime, timezone
from fractions import Fraction as F
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from conflict import HERE, frontier, risks

def main():
    archive=json.loads((HERE/'conflict.json').read_text())['rows']
    base=json.loads((HERE.parent/'throughflow/overlap-records.json').read_text())['rows'][0]
    row=archive[0]
    assert (base['core'],base['i'])==(row['core'],row['i'])==('berea',0)
    raw,free=frontier(base['mass'])
    best=list(map(F,row['contrasts'][0]['minimum']))
    def excess(t):
        x=[raw[0]+row['high']+t,row['middle']+raw[1]+free-t,row['middle']+raw[2]+free-t]
        v,_=risks(x,F(1,2),row['total'])
        return [100*float(a-b) for a,b in zip(v,best)]
    curve=np.array([excess(F(i*free,100)) for i in range(101)])
    minimax=excess(F(row['contrasts'][0]['t']))
    fig,(left,right)=plt.subplots(1,2,figsize=(7.,2.35),gridspec_kw={'width_ratios':[1.06,1]},
                                   layout='constrained')
    left.plot(*curve.T,color='#235979',linewidth=2)
    diagonal=max(curve[:,1])*1.04
    left.plot([0,diagonal],[0,diagonal],color='#8c8c8c',linestyle=':',linewidth=1)
    left.scatter(*minimax,s=24,color='#a54314',zorder=3)
    left.annotate('Best compromise',minimax,xytext=(7,4),textcoords='offset points',fontsize=8)
    left.set(title='One fixed section, half strength',xlabel='Worst-one excess (% of nominal)',
             ylabel='Worst-three excess (%)',xlim=(0,1.04*max(curve[:,0])),ylim=(0,1.12*max(curve[:,1])))
    for core,colour,offset in [('berea','#235979',-.11),('bei','#a54314',.11)]:
        vals=np.array([[100*float(F(r['contrasts'][j]['upper'])) for j in (1,0,2)]
                       for r in archive if r['core']==core])
        for j in range(3):
            right.scatter(j+offset+np.linspace(-.06,.06,len(vals)),vals[:,j],
                          s=8,alpha=.75,color=colour,label=core.title() if j==0 else None)
    right.set(title='All 32 sections',xticks=[0,1,2],xticklabels=['0.2','0.5','0.8'],
              xlabel='Retained permeability fraction',ylabel='Minimax excess (% of nominal)',
              ylim=(0,.85),xlim=(-.42,2.42))
    right.legend(frameon=False,loc='upper right',fontsize=8,ncol=2,handlelength=.7)
    for ax in (left,right):
        ax.grid(axis='y',linewidth=.5,color='#dddddd')
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_size(9)
    fig.savefig(HERE/'conflict.pdf',metadata={'CreationDate':datetime(2026,11,30,tzinfo=timezone.utc)})
    plt.close(fig)

if __name__=='__main__':
    main()
