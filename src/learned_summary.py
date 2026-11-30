import pandas as pd
from stats import interval

def contrast(df,axis,names,value):
    a,b=[df[df[axis]==v].pivot(index='seed',columns='id',values=value) for v in names]
    return dict(first=names[0],reference=names[1],mean_first=a.values.mean(),mean_reference=b.values.mean(),
                **dict(zip(('difference','lo','hi'),interval((a-b).to_numpy(),a.columns.to_numpy()))))
if __name__=='__main__':
    sparse=pd.read_csv('results/partial_supervision.csv')
    adapter=pd.read_csv('results/raw/adapter.csv.gz')
    rows=[]
    for d,key,names,metric,cohort in [(sparse,'supervision',('sparse','full'),'u_mse','sparse'),
                                       (adapter,'method',('hip','gru'),'hidden','adapter')]:
        for (sys,layout),g in d[d.h==4].groupby(['system','layout']):
            rows.append(dict(system=sys,layout=layout,cohort=cohort,metric=metric,**contrast(g,key,names,metric)))
    pd.DataFrame(rows).to_csv('results/learned_comparisons.csv',index=False)
