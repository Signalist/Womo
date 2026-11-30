import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data=pd.read_csv('summary.csv')
names={'proposal':'Linear MPC alone','old_fd':'Finite difference','exact':'Full tangent','coarse':'Coarse tangent','reuse':'Reuse MPC response'}
colors=['#636363','#9e4826','#236a89','#268156','#90659b']
fig,axes=plt.subplots(1,2,figsize=(10,4.4),sharey=False)
for hold,ax in zip([1,3],axes):
    for i,(method,label) in enumerate(names.items()):
        block=data[(data.hold==hold)&(data.method==method)].sort_values('horizon')
        ax.plot(block.total,block.J,color=colors[i],linewidth=.9,alpha=.7)
        for rec,marker in zip(block.itertuples(),['o','s']):
            ax.scatter(rec.total,rec.J,color=colors[i],marker=marker,s=46,zorder=3)
        if hold==1:ax.plot([],[],color=colors[i],label=label)
    ax.set_yscale('log')
    ax.set_title(f'Segment duration {0.12*hold:.2f}')
    ax.grid(True,which='both',alpha=.18)
    ax.set_xlabel('Mean decision time (ms)')
axes[0].set_ylabel('Mean closed-loop cost (lower is better)')
axes[1].plot([],[],marker='o',linestyle='',color='k',label='Horizon 3')
axes[1].plot([],[],marker='s',linestyle='',color='k',label='Horizon 6')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower left',bbox_to_anchor=(.05,-.01),frameon=False)
axes[1].legend(loc='upper right',frameon=False)
fig.tight_layout(rect=[0,.15,1,1])
fig.savefig('quality_cost.png',dpi=160)

