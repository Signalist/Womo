"""Generate the two report figures using reported raw rows; shaded regions bootstrap whole worlds."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stats import interval
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'savefig.dpi':155})
def mechanism():
    df=pd.concat([pd.read_json(f,lines=True) for f in Path('outputs').glob('final*/metrics.jsonl')]);fig,axes=plt.subplots(2,2,figsize=(8.5,5.8),sharex=True)
    methods={'adaptive':('Adaptive','#ad451c'),'maximin_wide':('Maximin, wide','#108173'),'dopt_wide':('D-opt, wide','#374d87')}
    for ax,(fam,lvl) in zip(axes.flat,[(f,l) for f in ('burgers','allen_cahn') for l in ('B','C')]):
        for method,(label,color) in methods.items():
            g=df.query('family==@fam and level==@lvl and method==@method')
            a=pd.DataFrame([dict(n=n,**interval(100*b.forced)) for n,b in g.groupby('n')])
            ax.plot(a.n,a.delta,'o-',ms=4,color=color,label=label);ax.fill_between(a.n,a.lo,a.hi,alpha=.12,color=color)
        ax.set_title(('Burgers' if fam=='burgers' else 'Allen–Cahn')+'  |  '+('in-library omission' if lvl=='B' else 'out-of-library omission'))
        ax.set_xticks([32,64,128]);ax.grid(axis='y',alpha=.17)
    for ax in axes[:,0]:ax.set_ylabel('Forced trajectory error (%)')
    for ax in axes[-1]:ax.set_xlabel('Full trajectory queries')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False);fig.tight_layout(rect=(0,.06,1,1));fig.savefig('forced.png');plt.close(fig)
def control():
    df=pd.read_json('outputs/test/metrics.jsonl',lines=True)
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.8))
    for ax,col,scale,label in zip(axes,['response','objective'],[100,1000],['Response error (%)','Realized cost (× 1,000)']):
        p=df.pivot(index='seed',columns='method',values=col)
        for _,r in p.iterrows():ax.plot([0,1],scale*r[['direct_pair','structured_pair']],color='#48677c',alpha=.37,lw=.9)
        ax.plot([0,1],scale*p[['direct_pair','structured_pair']].mean(),'o-',color='#a03c19',lw=2,label='Mean')
        ax.set_ylabel(label);ax.set_xlim(-.22,1.22);ax.set_xticks([0,1],['Direct + paired','Affine + paired']);ax.grid(axis='y',alpha=.17)
    axes[0].legend(frameon=False);fig.tight_layout();fig.savefig('paired.png');plt.close(fig)
if __name__=='__main__':(mechanism if sys.argv[1]=='mechanism' else control)()
