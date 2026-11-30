"""Visualize actual material fields for the first two-query lower-bound witness."""
import json
from datetime import datetime, timezone
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from darcy import HERE, N, transform, volume

rows=json.loads((HERE/'darcy.json').read_text())
row=next(r for r in rows if r['witness'] is not None)
z,y,x=row['zyx']
cut=np.asarray(volume('berea')[z,y:y+64,x:x+64])
k=.2+1.8*(cut>0).reshape(N,4,N,4).mean(axis=(1,3))
w=row['witness']
states=sorted(set(v for pair in w['pairs'] for v in pair))
fig,axes=plt.subplots(1,len(states),figsize=(7.0,2.85))
fig.subplots_adjust(left=.035,right=.91,bottom=.25,top=.88,wspace=.12)
for ax,g in zip(axes,states):
    im=ax.imshow(transform(k,g),origin='lower',vmin=.2,vmax=2.,cmap='gray',interpolation='nearest')
    for px,py,width,height,color,style in [(12.5,4.5,3,6,'#a82b12','-'),(10.5,10.5,5,5,'#236cba','--')]:
        ax.add_patch(Rectangle((px,py),width,height,fill=False,color=color,ls=style,lw=1.8))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f'Orientation {g}',fontsize=10)
    label='accept' if w['risk'][g]<=w['target'] else 'reject'
    ax.set_xlabel(f'Risk {w["risk"][g]:.4f}   {label}',fontsize=9)
cax=fig.add_axes([.925,.29,.014,.52])
fig.colorbar(im,cax=cax,ticks=[.2,2.],label='Coefficient')
fig.text(.46,.055,'Solid outline: edge defect     Dashed outline: corner defect',ha='center',fontsize=9)
fig.savefig(HERE/'darcy_witness.pdf',bbox_inches='tight',
            metadata={'CreationDate':datetime(2026,11,30,tzinfo=timezone.utc)})
