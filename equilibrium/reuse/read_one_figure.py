"""Which local reads recover the pressure tolerance on the locked spatial test?"""
import argparse
from datetime import datetime, timezone
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from pressure_gap import HERE, read
from read_one import MENU, label
from read_one_study import LOCK, ORACLE, TEST
from taper import GROUP, N, TOP


def main(guarantees=False):
    selected = {r['index']:r['policy']['priced'] for r in read(TEST.name) if r['policy']}
    rows = read(ORACLE.name)
    bands = {g:int(np.where((GROUP.reshape(N,N)==g) & TOP)[0].min()//8) for g,_ in MENU}
    out = np.zeros((2,len(rows),N),dtype=int)
    cmap = ListedColormap(['white','#e1e3e5','#c58428','#227d73'])
    robust = set()
    if guarantees:
        from before_read import PROOF
        from reply_precision import FILE
        for r in read(PROOF.name):
            if r['panel'] == 'reservoir':
                robust.update((r['index'],int(j)) for j,v in r['locations'].items() if v['status']=='pass')
        assert not read(FILE.name)['unresolved']
        robust.add((39,selected[39]))
        assert len(robust)==24
        cmap = ListedColormap(['white','#e3e5e6','#bd8024','#88c9c2','#16534d'])
    values = {'fail':1,'unresolved':2,'pass':3}
    for i,r in enumerate(rows):
        for idx, item in enumerate(r['reads']):
            g,c = MENU[idx]
            value = values[label(item['bounds'])]
            if (r['index'],idx) in robust:
                assert value==3
                value=4
            out[bands[g],i,c] = value
    fig, axes = plt.subplots(1,2,figsize=(7,2.85),sharey=True)
    fig.subplots_adjust(left=.09,right=.99,top=.88,bottom=.28,wspace=.10)
    fixed_group,fixed_col = MENU[json.loads(LOCK.read_text())['location']]
    for band,ax in enumerate(axes):
        ax.imshow(out[band],aspect='auto',interpolation='nearest',vmin=0,vmax=len(cmap.colors)-1,cmap=cmap)
        for i,r in enumerate(rows):
            g,c = MENU[selected[r['index']]]
            if band == bands[g]:
                ax.plot(c,i,marker='o',markersize=4.1,markerfacecolor='none',
                        markeredgecolor='white' if (r['index'],selected[r['index']]) in robust else '#171717',markeredgewidth=.85)
        if band == bands[fixed_group]:
            ax.axvline(fixed_col,ls=':',lw=1,color='#333')
        ax.axhline(5.5,color='white',lw=1.1)
        ax.set_title(f'Regional band, rows {8*band}–{8*band+7}',fontsize=9)
        ax.set(xticks=[0,8,16,24,31],xlabel='Column of local read',
               yticks=range(len(rows)),yticklabels=[r['index'] for r in rows])
        ax.tick_params(axis='both',labelsize=7,length=2)
        ax.xaxis.label.set_size(8)
        for spine in ax.spines.values():
            spine.set_linewidth(.55)
    axes[0].set_ylabel('Reservoir layer',fontsize=8)
    handles = [Patch(color=cmap.colors[i],label=s) for i,s in [(3,'Recovered'),(1,'Impossible'),(2,'Unresolved')]]
    if guarantees:
        handles = [Patch(color=cmap.colors[i],label=s) for i,s in
                   [(4,'All replies'),(3,'Observed only'),(1,'Failed on observation'),(2,'Undecided on observation')]]
    handles.extend([Line2D([],[],marker='o',color='#171717',markerfacecolor='none',ls='none',
                           markersize=4.5,label='Price rule'),
                    Line2D([],[],color='#333',ls=':',lw=1,label='Fixed read')])
    fig.legend(handles=handles,loc='lower center',ncol=3 if guarantees else 5,frameon=False,fontsize=8,columnspacing=1.1)
    output = 'read-guarantees.pdf' if guarantees else 'read-one.pdf'
    fig.savefig(HERE/output,metadata={'CreationDate':datetime(2026,12,1,tzinfo=timezone.utc)})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--guarantees',action='store_true')
    main(parser.parse_args().guarantees)
