"""Illustrate what the extra channel sees and the observed threshold dependence."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from model import HERE, POSITIONS, THRESHOLDS, darcy

plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def main():
    stats = json.loads((HERE/'statistics.json').read_text())['groups']
    dev = json.loads((HERE/'development.json').read_text())
    fig,axes = plt.subplots(1,4,figsize=(6.6,1.55),gridspec_kw={'width_ratios':[1,1,1.65,1.65]})
    for ax,key,title in zip(axes[:2],['historical','selected'],['Eastern half','Selected subset']):
        indices=POSITIONS[dev[key]]
        field=(darcy.ORBITS==darcy.ORBITS.flat[indices[0]]).astype(int)
        field.ravel()[list(indices)]=2
        ax.imshow(field,vmin=0,vmax=2,cmap=ListedColormap(['#f4f4f2','#afbed0','#182f4d']),
                  interpolation='nearest')
        ax.set(xticks=[],yticks=[],title=title)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax,core,title in zip(axes[2:],['berea','bei'],['Berea','Held rock (Bei)']):
        for arm,color,marker in [('pooled','#334658','o'),('historical','#be6e34','s'),('selected','#1a8072','^')]:
            count=[r['member'] for r in stats[core+'_solid'][arm]['by_threshold']]
            ax.plot(range(5),count,color=color,marker=marker,lw=1,ms=3,label=arm)
        ax.set(title=title,xticks=range(5),xticklabels=[f'{v:.2f}' for v in THRESHOLDS],
               xlabel='Threshold / nominal',ylim=(-12,None))
        ax.tick_params(axis='x',labelrotation=45,labelsize=6,pad=1)
        ax.tick_params(axis='y',labelsize=7,pad=1)
    ymax=max(a.get_ylim()[1] for a in axes[2:])
    for ax in axes[2:]:
        ax.set_ylim(-12,ymax)
    axes[2].set_ylabel('Member solves')
    fig.subplots_adjust(left=.02,right=.99,bottom=.32,top=.84,wspace=.52)
    fig.savefig(HERE/'transfer.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

if __name__=='__main__':
    main()
