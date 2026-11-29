import numpy as np,pandas as pd
from common import *
from physics import evolve
rows=[]
for family in ('linear','burgers','allen'):
 for q in (1,2):
    for size in (64,128):
        x=coordinates(size);z=np.zeros(7);z[0]=.06
        if family=='burgers':z[1]=-1
        if family=='allen':z[2:4]=[.85,-.85]
        c=z.copy();d=z.copy()
        if family=='linear':c[0]+=.22/q**2;d[2]-=.22
        else:c[6]=.48;d[2]-=.48
        for changed in [False,True]:
            u=.7*np.sin(q*x+.3)
            if changed:u+=.42*np.cos((q+2)*x) if family=='linear' else .35
            v=evolve(u,c,np.zeros(size),.04,6,16);w=evolve(u,d,np.zeros(size),.04,6,16)
            rows.append(dict(family=family,q=q,grid=size,changed=changed,field_gap=np.linalg.norm(v-w)/np.linalg.norm(v),rms=np.sqrt(np.mean((v[-1]-w[-1])**2))))
df=pd.DataFrame(rows);df.to_csv('identity.csv',index=False);print(df.groupby(['family','changed']).field_gap.agg(['min','max']))
