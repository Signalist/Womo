"""Replay investment-ordered qualified design search with a single energy-share return."""
import csv
from statistics import median
from time import perf_counter,process_time

import numpy as np

from pipe_qualification import EXP,HERE,SIZES,Toolkit,bank,inputs,sections_from


def bridge_at_reference(nodes,pipes):
    # Follow the unbranched inlet until the first split. Demand flow there is exact.
    incidence={}
    for j,p in enumerate(pipes):
        for n in p[1:3]:
            incidence.setdefault(n,[]).append(j)
    demand={n[0]:float(n[2]) for n in nodes}
    remaining=sum(demand.values())
    previous=None
    node='1'
    losses=np.zeros(len(pipes))
    while True:
        options=[j for j in incidence[node] if j!=previous]
        if len(options)!=1:
            return losses
        previous,=options
        p=pipes[previous]
        losses[previous]=4.727*float(p[3])*(remaining/(101.94*float(p[5])))**EXP/(40/12)**4.871
        node=p[2] if node==p[1] else p[1]
        remaining-=demand[node]


def prefixes(v):
    # Write both orders explicitly, to avoid cancellation in a short reverse prefix.
    return {'forward':np.r_[0.,np.cumsum(v)],'reverse':np.r_[0.,np.cumsum(v[::-1])],
            'uniform':np.array([0.])}


def run(path,lib,method):
    begin=perf_counter()
    sections=sections_from(path)
    pipes=sections['[PIPES]']
    nodes=sections['[JUNCTIONS]']
    length=np.array([float(p[3]) for p in pipes])
    candidates=sorted(((1.1*np.dot(length,np.asarray(d)**1.5),idx,order,j,d)
                       for idx,(order,j,d) in enumerate(bank())),key=lambda c:c[:2])
    toolkit=Toolkit(path,lib)
    count=0
    skips=0
    prep=0
    prices={}
    try:
        if method!='direct':
            drops=bridge_at_reference(nodes,pipes)
            prices=prefixes(drops)
            drop40=sum(drops)
            coeff={s:(40/s)**4.871 for s in SIZES}
        if method=='energy':
            same,flow=toolkit.result((40,)*34)
            prep=1
            work=np.array([4.727*float(p[3])*(abs(f)/(101.94*float(p[5])))**EXP*abs(f)/(40/12)**4.871
                           for p,f in zip(pipes,flow,strict=True)])
            ref_loss=sum(work)/sum(float(n[2]) for n in nodes)
            share=prefixes(work/sum(work))
            weights={s:coeff[s]**(-1/EXP) for s in SIZES}
        for cost,idx,order,j,d in candidates:
            a,b=min(d),max(d)
            if method!='direct':
                bridge=prices[order][j]*coeff[b]+(drop40-prices[order][j])*coeff[a]
                if bridge>70+1e-7:
                    continue
            if method=='energy':
                p=share[order][j]
                lb=ref_loss*((1-p)*weights[a]+p*weights[b])**(-EXP)
                if lb>70+1e-7:
                    skips+=1
                    continue
            if method=='energy' and a==b==40:
                h=same
            else:
                h,_=toolkit.result(d,with_flow=False)
                count+=1
            if min(h)>=30:
                break
        else:
            raise AssertionError('no qualified design in bank')
    finally:
        toolkit.close()
    return dict(method=method,index=idx,cost=cost,reference=prep,direct=count,
                energy_only_skips=skips,seconds=perf_counter()-begin)


def main():
    path,lib=inputs()
    with (HERE/'pipe-qualification.csv').open() as stream:
        truth=[bool(int(r['qualified'])) for r in csv.DictReader(stream)]
    methods=['direct','bridge','energy']
    start=process_time()
    rows=[]
    for repeat in range(15):
        for method in methods[repeat%3:]+methods[:repeat%3]:
            result=run(path,lib,method)
            assert truth[result['index']]
            rows.append(dict(repeat=repeat,**result))
    length=np.array([float(p[3]) for p in sections_from(path)['[PIPES]']])
    best=min((1.1*np.dot(length,np.asarray(d)**1.5),i) for i,(_,_,d) in enumerate(bank()) if truth[i])
    assert all((r['cost'],r['index'])==best for r in rows)
    assert len({r['index'] for r in rows})==1 and len({r['cost'] for r in rows})==1
    assert sum(r['direct']+r['reference'] for r in rows)<=6500 and process_time()-start<30
    with (HERE/'pipe-design-replay.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for method in methods:
        batch=[r for r in rows if r['method']==method]
        print(batch[0], 'median',median(r['seconds'] for r in batch))


if __name__=='__main__':
    main()
