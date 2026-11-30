"""Recreate the specimen-level effect sizes and the threshold-width figure."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from compromise_verify import HERE, UNIT


def inputs():
    with gzip.open(HERE/'compromise.json.gz','rt') as stream:
        primary = json.load(stream)
    with gzip.open(HERE/'compromise-controls.json.gz','rt') as stream:
        control = json.load(stream)
    with gzip.open(HERE/'compromise-affine.json.gz','rt') as stream:
        affine = json.load(stream)['rows']
    standalone = json.loads((HERE/'affine-certificate.json').read_text())
    original = json.loads((HERE/'taper.json').read_text())['rows']
    data = []
    for src,r,c,a,s in zip(original,primary['rows'],control['rows'],affine,standalone,strict=True):
        assert (src['rock'],src['i'])==(r['rock'],r['i'])==(c['rock'],c['i'])
        assert (r['rock'],r['i'])==(a['rock'],a['i'])==(s['rock'],s['i'])
        assert s['bounds'][0] <= r['bounds'][1] and s['bounds'][1] >= a['physical'][0]
        effect = np.array(r['bounds'])/UNIT
        allowance = 4*src['rounding_l1']
        relation = 'above' if effect[0]>allowance else 'within' if effect[1]<=allowance else 'overlap'
        data.append(dict(rock=r['rock'],i=r['i'],conflict=src['arms']['full']['decision']=='no',
                         optimum=effect,aggregate=np.array(c['comparison']['aggregate'])/UNIT,
                         minnorm=np.array(c['comparison']['minnorm'])/UNIT,affine=np.array(a['physical'])/UNIT,
                         standalone=np.array(s['bounds'])/UNIT,
                         norm_error=c['comparison']['error']/UNIT,relation=relation))
    return data,primary,control


def describe(rows):
    values = np.array([r['optimum'] for r in rows])*100
    fmt = lambda v: [float(f'{e:.9g}') for e in v]
    return dict(n=len(rows),minimum=fmt(values.min(axis=0)),median=fmt(np.median(values,axis=0)),
                maximum=fmt(values.max(axis=0)),rounding=dict(Counter(r['relation'] for r in rows)))


def main():
    rows,primary,control = inputs()
    for label,subset in [('all',rows),('117',[r for r in rows if r['conflict']])]+[
            (s,[r for r in rows if r['rock']==s]) for s in sorted({r['rock'] for r in rows})]:
        print(label,describe(subset))
    print('LPs',sum(r['lp'] for r in primary['rows']),'CPU',primary['cpu_s'],control['cpu_s'],
          'width',max(r['bounds'][1]-r['bounds'][0] for r in primary['rows'])/UNIT,
          'resolved',sum(r['resolved'] for r in primary['rows']),
          'positive lower',sum(r['bounds'][0]>0 for r in primary['rows']),
          'min-norm error',max(r['norm_error'] for r in rows))
    conflict = [r for r in rows if r['conflict']]
    for key in ('aggregate','minnorm','affine'):
        values = [r[key] for r in conflict]
        gap = [[r[key][0]-r['optimum'][1],r[key][1]-r['optimum'][0]] for r in conflict]
        print(key,'median %',100*np.median(values,axis=0),'paired median gap %',100*np.median(gap,axis=0),
              'improvement',sum(g[0]>0 for g in gap),'tie or unresolved',sum(g[0]<=0 for g in gap))
    fig,(ax,rocks)=plt.subplots(1,2,figsize=(7.,2.6),width_ratios=(1.45,1.),layout='constrained')
    colors={'optimum':'#17647a','minnorm':'#b34f24','aggregate':'#655482','affine':'#c38b11'}
    for key,name in [('aggregate','Aggregate LP'),('minnorm','Minimum norm'),('optimum','Best compromise'),('affine','Affine minimax')]:
        intervals = 100*np.array([r[key] for r in rows])
        x = np.unique(np.r_[1e-5,intervals[intervals>1e-5],max(1.,1.1*intervals.max())])
        low = (intervals[:,0,None]>x).sum(axis=0)
        high = (intervals[:,1,None]>x).sum(axis=0)
        ax.step(x,low,where='post',color=colors[key],label=name,linewidth=1.35,linestyle='--' if key=='affine' else '-')
        ax.fill_between(x,low,high,step='post',color=colors[key],alpha=.20)
    ax.set(xscale='log',xlim=(1e-5,1),ylim=(-4,147),yticks=[0,36,72,108,144],
           xlabel='Allowed excess (% of nominal pressure)',ylabel='Sections exceeding tolerance')
    ax.legend(frameon=False,fontsize=7,loc='upper right')
    for i,s in enumerate(sorted({r['rock'] for r in rows})):
        effects=np.array([r['optimum'] for r in rows if r['rock']==s])*100
        mid=np.median(effects,axis=0)
        # All sixteen sections stay visible; horizontal segment is their median bracket.
        for j,(lo,hi) in enumerate(effects):
            yy=i+(j-7.5)*.029
            rocks.plot([lo,hi],[yy,yy],color='#8dabb1',lw=.7)
            rocks.scatter(.5*(lo+hi),yy,s=5,color='#8dabb1',linewidths=0)
        rocks.scatter(np.mean(mid),i,s=13,color=colors['optimum'],marker='D')
    rocks.set(yticks=np.arange(9),yticklabels=[f'S{j+1}' for j in range(9)],
              xlabel='Best compromise (% of nominal pressure)',ylim=(8.7,-.7))
    for panel in (ax,rocks):
        panel.tick_params(labelsize=8)
        panel.xaxis.label.set_size(8)
        panel.yaxis.label.set_size(8)
        panel.grid(axis='x',lw=.5,color='#dedede')
        panel.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'compromise.pdf',metadata={'CreationDate':datetime(2026,11,30,tzinfo=timezone.utc)})
    plt.close(fig)


if __name__=='__main__':
    main()
