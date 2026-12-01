"""Show the frozen 48 Bolstern windows and the certified column-31 policies."""
import csv
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from pressure_gap import HERE
from regional_bolstern import URL, tiles


def main():
    with (HERE/'regional-bolstern.csv').open() as f:
        cases = list(csv.DictReader(f))
    rows = {int(r['tile']):r for r in cases if r['read']=='61'}
    remote = {int(r['tile']) for r in cases if r['read']=='59' and r['nonlinear']=='8' and r['necessary']=='8'}
    assert len(rows)==48 and len(list(tiles()))==48
    path = HERE.parents[1]/'.cache'/'analog-sections'/Path(URL).name
    with ZipFile(path) as z:
        grid=np.fromstring(z.read('Data/bolstern_data/bolstern_K.txt').decode(),sep=' ')[2:].reshape(151,400)[:140]
    fig,ax=plt.subplots(figsize=(7.0,3.3),layout='constrained')
    im=ax.imshow(np.log10(grid),extent=(0,20,7,0),origin='upper',cmap='Greys',vmin=-6.1,vmax=-1)
    symbols={'affine passes':('o','#69bbed','Affine suffices'),
             'one region necessary and sufficient':('D','#ef8650','Only region 21 needs to bend'),
             'common policy':('s','#e6c763','Feasible, minimum support open'),
             'unresolved':('X','#ba5caa','Unresolved'),
             'unrestricted failure':('v','#f37a9c','All common rules excluded')}
    for r in rows.values():
        x,y=int(r['x'])*.05,int(r['y'])*.05
        ax.add_patch(plt.Rectangle((x,y),1.6,1.6,fill=False,color='white',lw=.5,alpha=.8))
        marker,color,_=symbols[r['status']]
        if int(r['tile']) in remote:
            ax.add_patch(plt.Rectangle((x+.04,y+.04),1.52,1.52,fill=False,color='#dc362c',lw=2))
        ax.plot(x+.8,y+.8,marker=marker,color=color,markersize=6,markeredgecolor='#242424',markeredgewidth=.65)
    handles=[Line2D([],[],linestyle='',marker=m,markerfacecolor=c,markeredgecolor='#242424',label=l)
             for s,(m,c,l) in symbols.items() if any(r['status']==s for r in rows.values())]
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=8)
    ax.set(xlabel='Horizontal position (m)',ylabel='Depth (m)',xlim=(0,20),ylim=(7,0))
    fig.colorbar(im,ax=ax,shrink=.70,label=r'$\log_{10} K$ (m/s)')
    epoch=datetime(2026,12,1,tzinfo=timezone.utc)
    fig.savefig(HERE/'regional-bolstern.pdf',metadata={'CreationDate':epoch,'ModDate':epoch})


if __name__=='__main__':
    main()
