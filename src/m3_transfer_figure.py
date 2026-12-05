"""Fraction of each contest needed to verify its winner or complete ranking."""
import json

import matplotlib.pyplot as plt
import numpy as np

from m4_archive import OUT


def main():
    def load(name):
        return json.loads((OUT/(name+'.json')).read_text())
    m3 = load('m3_transfer')
    m4 = load('m4_verification')['menus']['entrants']['hindsight']
    price4 = load('m4_risk_prices')
    winner4 = next(d['mean_series'] for d in load('m4_risk')['summary']
                   if (d['task'],d['method'],d['alpha'])==('winner','shared',.05))
    rank4 = next(d['mean_series'] for d in load('m4_risk_discovery')['summary']
                 if (d['task'],d['method'],d['alpha'])==('ranking','neighbors',.05))
    no_pilot4 = next(d['mean_series'] for d in load('m4_risk_discovery')['summary']
                     if (d['task'],d['method'],d['alpha'])==('winner','neighbors',.05))
    no_pilot3 = load('m3_nomination')['followup']['discovery']['mean_series']
    groups = [('M4 winner',100000,m4['winner']['upper'],winner4,no_pilot4,price4['winner']['results'][1]['weighted']['mean_series']),
              ('M3 winner',3003,m3['cover']['winner']['upper'],m3['risk']['shared']['mean_series'],no_pilot3,m3['ledger']['winner']['mean_series']),
              ('M4 ranking',100000,m4['ranking']['upper'],np.nan,rank4,price4['ranking']['results'][1]['weighted']['mean_series']),
              ('M3 ranking',3003,m3['cover']['ranking']['upper'],np.nan,m3['risk']['discovery']['mean_series'],m3['ledger']['ranking']['mean_series'])]
    fig,ax = plt.subplots(figsize=(3.35,2.5))
    ys = np.array([3.2,2.2,.8,-.2])
    colors = ['#25282a','#006da5','#7856a1','#a34417']
    for i,(title,marker) in enumerate([('Zero-error certificate','s'),('5% pilot nominee','o'),('5% no nominee','D'),('5% ledger audit','^')]):
        x = [100*g[2+i]/g[1] for g in groups]
        ax.scatter(x,ys+.17*(1.5-i),label=title,color=colors[i],marker=marker,s=23,clip_on=False,zorder=3)
    ax.set(xlim=(-1,102),ylim=(-.7,3.7),yticks=ys,yticklabels=[g[0] for g in groups],xticks=[0,25,50,75,100])
    ax.set_xlabel('Share of series read (%)',fontsize=8)
    ax.tick_params(axis='both',labelsize=7.5,length=0)
    ax.grid(axis='x',alpha=.23)
    ax.axhline(1.5,color='.83',lw=.6)
    ax.spines[['top','right','left']].set_visible(False)
    ax.legend(loc='lower center',bbox_to_anchor=(.42,1.005),ncol=2,frameon=False,fontsize=6.7,columnspacing=1,handletextpad=.15)
    fig.tight_layout(pad=.5)
    fig.savefig(OUT/'m3_transfer_price.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    main()
