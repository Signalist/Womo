import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from common import *
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
def identify():
    df=pd.read_csv('test_summary.csv');fig,axes=plt.subplots(1,3,figsize=(11.5,3.7),sharey=True)
    for ax,f in zip(axes,['linear','burgers','allen']):
        for m,label,color in [('adaptive','Cost-aware separation','#bd501f'),('topt','Local T design','#007c74'),('physical','Fixed physics rule','#615797'),('random','Random','#778795'),('time_only','Ambiguous inputs','#9d8d65')]:
            s=df.query('family==@f and method==@m').sort_values('q');ax.plot(s.q,s.correct,'o-',ms=3,color=color,label=label)
        ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32],labels=[1,2,4,8,16,32]);ax.set_ylim(-.035,1.04);ax.set(xlabel='Full experiments',title={'linear':'Diffusion / decay','burgers':'Burgers mean coupling','allen':'Allen–Cahn mean coupling'}[f]);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Correct unique declaration');fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,fontsize=8,frameon=False)
    fig.tight_layout(rect=(0,.075,1,1));fig.savefig('identification.png',dpi=145)
def response():
    d=pd.read_csv('control_paired.csv');s=d.query("metric=='J' and other=='paired' and term==2.5")
    fig,axes=plt.subplots(1,2,figsize=(8,3.6))
    for ax,mode in zip(axes,['work','wall']):
        x=s[s['mode']==mode].sort_values(['family','hold']);y=np.arange(len(x))
        ax.errorbar(1000*x.delta,y,xerr=np.array([x.delta-x.lo,x.hi-x.delta])*1000,fmt='o',color='#087d77',capsize=3)
        ax.axvline(0,color='#333',lw=.8);ax.set_yticks(y,[('Allen–Cahn' if r.family=='allen' else 'Burgers')+f' / {dt*r.hold:.2f}' for r in x.itertuples()])
        ax.set_xlabel('Cost difference × 1,000');ax.set_title('Fixed candidate count' if mode=='work' else 'Common soft deadline')
    fig.tight_layout();fig.savefig('task_effect.png',dpi=145)
if __name__=='__main__':(response if Path.cwd()==p2 else identify)()
