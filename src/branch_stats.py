import pandas as pd
from stats import interval
d=pd.read_csv('results/branches.csv')
rows=[]
for (split,s,h),g in d.groupby(['split','system','h']):
    for metric in ('absolute','response','common'):
        t=g.pivot(index='id',columns=['command','layout'],values=metric)
        a=t['sustain','crossed']-t['sustain','locked']
        b=t['alternate','crossed']-t['alternate','locked']
        for name,arr in [('sustain',a),('alternate',b),('interaction',a-b)]:
            mean,lo,hi=interval(arr.values[None],t.index.to_numpy())
            rows.append(dict(split=split,system=s,h=h,metric=metric,command=name,delta=mean,lo=lo,hi=hi,
                             locked=t[name,'locked'].mean() if name!='interaction' else None,
                             crossed=t[name,'crossed'].mean() if name!='interaction' else None))
out=pd.DataFrame(rows)
out.to_csv('results/branch_paired.csv',index=False)
print(out[(out.h==16)&(out.metric=='absolute')].round(5).to_string(index=False))
