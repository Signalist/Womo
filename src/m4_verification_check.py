"""Check official scores and certificates directly from decimal labels and issued endpoints."""
import csv
from decimal import Decimal, Inexact, localcontext
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from m4_archive import DATA, FREQUENCIES, OUT, organizer_scores

REAL=np.longdouble


def load_raw():
    info=pd.read_csv(DATA/'Dataset/M4-info.csv').set_index('M4id')
    ids=[]
    H=[]
    denom=[]
    targets=[]
    for kind in FREQUENCIES:
        rows=info[info.SP==kind]
        keys=sorted(rows.index,key=lambda s:int(s[1:]))
        h,lag=int(rows.Horizon.iloc[0]),int(rows.Frequency.iloc[0])
        ids.extend(keys)
        H.extend([h]*len(keys))
        scale={}
        with localcontext() as ctx, (DATA/f'Dataset/Train/{kind}-train.csv').open(newline='') as stream:
            ctx.prec=80
            ctx.traps[Inexact]=True
            reader=csv.reader(stream)
            next(reader)
            for key,*cells in reader:
                series=[Decimal(c) for c in cells if c and c!='NA']
                diff=sum(abs(x-y) for x,y in zip(series[lag:],series))
                scale[key]=REAL(str(diff))*h/(len(series)-lag)
        denom.extend(scale[k] for k in keys)
        df=pd.read_csv(DATA/f'Dataset/Test/{kind}-test.csv',dtype=str,index_col=0)
        targets.append(df.loc[keys].to_numpy(dtype=REAL).ravel())
    return np.array(ids),np.array(H),np.array(denom,dtype=REAL),np.concatenate(targets)


def endpoints(path, ids, h):
    names=subprocess.check_output(['unrar','lb',str(path)],text=True).splitlines()
    result=[]
    for key in ('lower','upper'):
        member,=[s for s in names if Path(s).name.lower().startswith(key)]
        with subprocess.Popen(['unrar','p','-inul',str(path),member],stdout=subprocess.PIPE) as proc:
            df=pd.read_csv(proc.stdout,dtype=str,index_col=0,skipinitialspace=True)
            if proc.wait()!=0:
                raise RuntimeError(f'Cannot open {member}')
        df.index=df.index.str.strip()
        assert df.index.is_unique and set(ids)==set(df.index)
        groups=[]
        for category in FREQUENCIES:
            keep=np.char.startswith(ids,category[0])
            cells=df.loc[ids[keep]].iloc[:,:int(h[keep][0])]
            groups.append(cells.apply(lambda series:series.str.strip()).to_numpy(dtype=REAL).ravel())
        result.append(np.concatenate(groups))
    return result


def score(issued,y):
    l,u=issued
    return u-l+40*(np.maximum(l-y,0)+np.maximum(y-u,0))


def direct_pair(a,b,y,weight,start,score_a,score_b):
    # Every scalar score difference is affine between consecutive endpoints and
    # constant on each exterior tail. Evaluate all four without the distance formula.
    low=np.minimum.reduce([score(b,z)-score(a,z) for z in (*a,*b)])
    floor=np.add.reduceat(low,start)/weight
    actual=score_b-score_a
    magnitude=np.maximum.reduce([abs(t) for t in (*a,*b,y)])
    error=2e-12*(1+np.add.reduceat(1+magnitude,start)/weight+abs(actual)+abs(floor))
    assert np.all(actual+error>=floor-error)
    # Secondary support sensitivity. Only coordinates with a negative endpoint
    # can lose an attainable minimum when the adjudicator requires y >= 0.
    negatives=np.minimum.reduce([*a,*b])<0
    if negatives.any():
        x=[v[negatives] for v in a]
        z=[v[negatives] for v in b]
        choices=[np.maximum(0,t) for t in (*x,*z)]
        low[negatives]=np.minimum.reduce([score(z,t)-score(x,t) for t in choices])
    positive_floor=np.add.reduceat(low,start)/weight
    return floor,actual,error,positive_floor


def check_prefix(order,depth,pairs,guard):
    previous=np.zeros(len(order),dtype=bool)
    previous[order[:depth-1]]=True
    current=previous.copy()
    current[order[depth-1]]=True
    def margin(mask):
        return np.array([np.where(mask,obs,lo).sum(dtype=REAL) for lo,obs,_,_ in pairs])
    ready=margin(current)-guard
    before=margin(previous)+guard
    assert ready.min()>0 and before.min()<0
    return dict(minimum_after=float(ready.min()),counterexample_before=float(before.min()))


def verify():
    assert np.finfo(REAL).eps<2e-19
    ids,h,denom,y=load_raw()
    assert np.all(denom>0) and np.all(y>=0)
    start=np.r_[0,np.cumsum(h)[:-1]]
    canonical=np.arange(len(ids))
    hashed=np.argsort([sha256(('m4-interval-'+s).encode()).hexdigest() for s in ids])
    forecast={}
    scores={}
    official=organizer_scores()
    errors=[]
    for name in official:
        f=endpoints(DATA/f'Prediction Intervals/PIs-{name}.rar',ids,h)
        forecast[name]=f
        scores[name]=np.add.reduceat(score(f,y),start)/denom
        group=official[name]
        assert all(abs(float(scores[name][np.char.startswith(ids,k[0])].mean())-v)<.000501
                   for k,v in zip(FREQUENCIES,group['by_frequency'],strict=True))
        errors.append(abs(float(scores[name].mean())-group['msis']))
    assert max(errors)<.00005001
    print('All 23 overall and 138 frequency scores verified from raw decimals',flush=True)
    published=json.loads((OUT/'m4_verification.json').read_text())
    submitted=pd.read_csv(OUT/'m4_verification_certificates.csv.gz',index_col=0)
    assert len(ids)==published['series'] and len(y)==published['targets']
    pairs={}
    checks={}
    for menu,data in published['menus'].items():
        names=[r['method'] for r in data['scores']]
        assert names==sorted(names,key=lambda n:scores[n].mean())
        spread=sum(np.maximum.reduce([forecast[n][s] for n in names])-np.minimum.reduce([forecast[n][s] for n in names])
                   for s in (0,1))
        public_span=np.add.reduceat(spread,start)/denom
        orders=dict(canonical=canonical,hash=hashed,span=np.lexsort((canonical,-public_span)))
        checks[menu]={}
        for target in ('winner','ranking'):
            links=[(names[0] if target=='winner' else names[i],names[i+1]) for i in range(len(names)-1)]
            for a,b in links:
                if (a,b) not in pairs:
                    pairs[a,b]=direct_pair(forecast[a],forecast[b],y,denom,start,scores[a],scores[b])
            matrix=[pairs[link] for link in links]
            floor=np.column_stack([r[0] for r in matrix])
            observed=np.column_stack([r[1] for r in matrix])
            error=np.column_stack([r[2] for r in matrix])
            # The decimal scale numerator is accumulated exactly. The conservative
            # per-row enclosure covers conversion, loss evaluation and <=48 additions.
            # Add a separate enclosure for the subsequent 100,000-row reduction.
            guard=error.sum(axis=0)+2e-13*np.maximum(abs(floor),abs(observed)).sum(axis=0)
            prefix={}
            for policy,order in orders.items():
                row=data['policies'][policy][target]
                depth=row['series']
                assert h[order[:depth]].sum()==row['targets']
                prefix[policy]=check_prefix(order,depth,matrix,guard)
            selected=submitted.loc[ids,menu+'_'+target].to_numpy(dtype=bool)
            margin=np.where(selected[:,None],observed,floor).sum(axis=0)-guard
            assert margin.min()>0
            oracle=data['hindsight'][target]
            dual=np.array(oracle['dual'],dtype=REAL)
            assert np.all(dual>=0)
            gain=observed-floor
            # Dual proof is valid for ALL purchase subsets, without a solver call.
            v=(-floor.sum(axis=0)-guard)@dual-np.maximum((gain+2*error)@dual-1,0).sum()
            v-=2e-12*(1+abs(floor.sum(axis=0))@dual+abs(gain@dual).sum())
            lower=int(np.ceil(v))
            assert lower==oracle['lower'] and selected.sum()==oracle['upper']
            one=[]
            one_upper=[]
            for i,pair in enumerate(links):
                gains=np.sort(gain[:,i]+2*error[:,i])[::-1].cumsum()
                one.append(int(np.searchsorted(np.r_[0,gains],-floor[:,i].sum()-guard[i],side='left')))
                by_gain=np.argsort(-gain[:,i],kind='stable')
                exact=gain[by_gain,i].cumsum()
                one_upper.append(int(np.searchsorted(np.r_[0,exact],-floor[:,i].sum()+guard[i],side='right')))
            j=int(np.argmax(one))
            assert max(one_upper)==one[j]
            positive=np.column_stack([r[3] for r in matrix])
            restricted_gain=observed-positive
            pos_bound=(-positive.sum(axis=0)-guard)@dual-np.maximum((restricted_gain+2*error)@dual-1,0).sum()
            pos_bound-=2e-12*(1+abs(positive.sum(axis=0))@dual+abs(restricted_gain@dual).sum())
            checks[menu][target]=dict(lower=lower,upper=int(selected.sum()),dual_value_lower=float(v),
                                      primal_margin_lower=float(margin.min()),largest_pair_price=one[j],
                                      largest_pair=list(links[j]),nonnegative_support_lower=int(np.ceil(pos_bound)),prefix=prefix)
            if menu=='entrants' and target=='winner':
                support=np.flatnonzero(dual>0)
                assert lower==selected.sum()
                removable=(gain+2*error<margin)&selected[:,None]
                assert not removable.all(axis=1).any()
                witnesses={}
                for r in support:
                    keep=np.arange(len(links))!=r
                    feasible=np.flatnonzero(removable[:,keep].all(axis=1))
                    assert len(feasible)>0
                    i=int(feasible[0])
                    witnesses[links[r][1]]=dict(rank=names.index(links[r][1])+1,
                                               omit_series=str(ids[i]),eligible_deletions=len(feasible),
                                               other_margins_lower=float((margin-gain[i]-2*error[i])[keep].min()))
                checks[menu][target]['necessary_and_sufficient_rivals_for_minimum_price']=witnesses
            print(menu,target,lower,selected.sum(),flush=True)
    result=dict(series=len(ids),realizations=len(y),official_scores_checked=23*7,
                max_overall_difference_to_publisher=max(errors),distinct_pairs=len(pairs),checks=checks)
    (OUT/'m4_verification_check.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    verify()
