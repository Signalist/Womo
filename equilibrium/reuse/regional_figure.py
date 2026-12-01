"""Show where a rule bends on two reads of the same mapped aquifer window."""
from fractions import Fraction as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from compromise_verify import ALLOCATION
from pressure_gap import HERE, read
from read_one import MENU, condition
from reply_unrounded import cases
from taper import GROUP, N, TOP


def main():
    _,_,_,mat,row,*_=next(v for v in cases() if v[:3]==('aquifer','Descalvado','section3.vti/13/172'))
    remote=read('regional-aquifer.json.gz')['rows'][0]['attempts'][0]['balance']
    local=read('regional-neighbor.json.gz')['attempts'][-1]['rule']
    fig,axes=plt.subplots(1,2,figsize=(7,2.65),gridspec_kw={'width_ratios':[1,1.3]},layout='constrained')
    ax,plot=axes
    ax.imshow(np.log10(mat),cmap='Greys',interpolation='nearest',alpha=.72,origin='upper')
    spec=[(59,8,25,remote,'#206675','-'),(61,21,29,local,'#aa4b28','--')]
    for idx,g,c,rule,color,style in spec:
        loc=MENU[idx]
        yy,xx=np.where((GROUP.reshape(N,N)==g)&TOP)
        ax.add_patch(Rectangle((xx.min()-.45,yy.min()-.45),np.ptp(xx)+.9,np.ptp(yy)+.9,
                              fill=False,ec=color,lw=1.6,ls=style))
        ax.text(xx.min()-1,(yy.min()+yy.max())/2,str(g),ha='right',va='center',color=color,
                weight='bold',bbox=dict(fc='white',ec='none',pad=1,alpha=.92))
        read_y=np.where(((GROUP.reshape(N,N)==loc[0])&TOP)[:,loc[1]])[0]
        ax.plot([loc[1]]*2,[read_y.min(),read_y.max()],color=color,ls=style,lw=1.8)
        sub=condition(row,loc,0)
        pos=sum(map(len,sub['columns'][:g]))+sub['columns'][g].index(c)
        knots=list(map(F,rule['knots']))
        x=[float(t/knots[-1]) for t in knots]
        y=[float(F(v[pos])/(ALLOCATION*row['mass'][g])) for v in rule['endpoints']]
        plot.plot(x,y,lw=2.2,ls=style,marker='o',ms=4,color=color,
                  label=f'Read column {loc[1]}, adjust region {g}')
    ax.set(xlabel='Column',ylabel='Row',xticks=[0,10,20,31],yticks=[0,8,16,24,31],title='One conductivity window')
    ax.tick_params(labelsize=8)
    plot.set(xlabel='Fraction of regional energy disclosed',ylabel='Allocated share of regional energy',
             xlim=(-.015,1.015),ylim=(-.03,1.03),title='Nonlinear part of the two policies')
    plot.grid(alpha=.19)
    plot.legend(loc='best',fontsize=8,framealpha=.93)
    fig.savefig(HERE/'regional-aquifer.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    main()
