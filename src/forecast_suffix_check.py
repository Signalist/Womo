"""Check the finite-answer lemma, paid decisions, and earliest native ACT5 prefix."""
import argparse
from hashlib import sha256
from fractions import Fraction
from itertools import combinations,product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from act5_acquisition_check import geometry, pair, read_source, window
from act5_acquisition import OUT, ROOT
from forecast_invariance import Schedule


def theorem():
    rng=np.random.default_rng(742011)
    comparisons=intersections=0
    for k,s,trial in product((2,3,4,5),(Fraction(0),Fraction(1,10),Fraction(1,2),Fraction(1)),range(10)):
        f=list(map(int,rng.integers(-6,7,k)))
        c=rng.integers(-6,7,(k,k)).tolist()
        sites=sorted(set(map(Fraction,f)))
        if len(sites)<2:
            continue
        test=set(sites)
        for left,right in zip(sites[:-1],sites[1:],strict=True):
            for a in range(k):
                for u,v in combinations(range(k),2):
                    dl=c[a][u]-c[a][v]+s*(abs(left-f[u])-abs(left-f[v]))
                    dr=c[a][u]-c[a][v]+s*(abs(right-f[u])-abs(right-f[v]))
                    if dl*dr<0:
                        test.add(left+(right-left)*dl/(dl-dr))
        def scores(x):
            return [-abs(x-f[a])+min(c[a][j]+s*abs(x-f[j]) for j in range(k)) for a in range(k)]
        values={x:scores(x) for x in test}
        for a,j in combinations(range(k),2):
            gap={x:v[a]-v[j] for x,v in values.items()}
            assert min(gap.values())==min(gap[x] for x in sites)
            assert max(gap.values())==max(gap[x] for x in sites)
            for l,r in zip(sites[:-1],sites[1:],strict=True):
                part=[gap[x] for x in sorted(test) if l<=x<=r]
                assert part==sorted(part) or part==sorted(part,reverse=True)
            comparisons+=1
        intersections+=len(test)-len(sites)
    f=np.array([[0,3,5],[5,2,3],[4,1,3],[5,1,3]])
    observed=-np.array([0,2,5])
    def result(answer):
        fixed=observed+np.sum(abs(f[:2,0]-answer)[:,None]-abs(f[:2]-answer[:,None]),axis=0)
        outcomes=[]
        for ids in product(range(3),repeat=2):
            z=f[np.arange(2,4),ids]
            extra=(abs(f[2:,0]-z)[:,None]-abs(f[2:]-z[:,None])).sum(axis=0)
            outcomes.append(pair(fixed+extra).min(axis=1))
        return np.min(outcomes,axis=0).tolist()
    ex=[result(reply) for reply in [*f[:2].T,np.array([5,2])]]
    assert [np.argmax(scores) for scores in ex]==[0,0,0,2]
    return dict(exact_coordinate_comparisons=comparisons,interior_intersections=intersections,
                counterexample_scores_times_ten=ex)


def invariant(menu,base,j, *, weighted=True):
    if len(menu)==0:
        return int(base.min(axis=-1).argmax())==j
    distance=abs(menu[:,:,None]-menu[:,None,:])
    for a in range(3):
        if a==j:
            continue
        for ell in range(3):
            linear=base[a]-base[j,ell]
            local=10*(distance[:,:,j]-distance[:,:,a])[:,:,None]+distance-distance[:,:,[ell]]
            def excludes(x):
                return x<0 or (x==0 and a>j)
            if excludes((linear+local.max(axis=1).sum(axis=0)).min()):
                continue
            if not weighted:
                return False
            if not any(excludes((32-v)*linear[u]+v*linear[w]+
                                ((32-v)*local[:,:,u]+v*local[:,:,w]).max(axis=1).sum())
                       for u,w in combinations(range(3),2) for v in range(1,32)):
                return False
    return True


def check_transcripts(menu,base,p):
    flat=menu.reshape(-1,3)
    def action(y):
        cost=abs(flat-y[:,None]).sum(axis=0)
        gain=cost[p]-cost
        return int((base+pair(gain)).min(axis=1).argmax())
    choices=[action(y) for y in flat.T]
    if len(set(choices))>1:
        return "coherent"
    # The production search supplies a proposed reply only. Reprice it in this verifier.
    state,witness=Schedule(menu,p).certificate(base*100,0)
    assert state=="variable" and witness[0]==0
    code=witness[1]
    mixed=flat[np.arange(len(flat)),list(map(int,code))]
    assert action(mixed)!=choices[0]
    return "mixed"


def act5(phase,raw):
    manifest=json.loads((ROOT/f"configs/icml/act5_{phase}.json").read_text())
    df=pd.read_csv(OUT/f"forecast_suffix_{phase}.csv.gz",dtype={"fixed":str})
    static=pd.read_csv(OUT/f"act5_invariance_{phase}.csv").set_index(["record","start","cap"])
    count=mixed=0
    separate_cost={}
    for name,meta in manifest["records"].items():
        path=raw/name
        assert sha256(path.read_bytes()).hexdigest()==meta["sha256"]
        voltage=read_source(path)
        file_rows=df[df.record==name]
        for t,group in file_rows.groupby("start"):
            f,y,future=window(voltage,t)
            hidden=f[7:].reshape(6,128,3)
            p,g,floor,hyp=geometry(f[:7].reshape(-1,3),y[:7].ravel(),hidden)
            base=pair(g)+floor.sum(axis=0)
            for cap,rows in group.groupby("cap"):
                options=np.array(list(combinations(range(6),cap)))
                proposals=(base+(pair(hyp)-floor[:,None])[options].sum(axis=1)).min(axis=-1).max(axis=-1).sum(axis=-1)
                chosen=options[proposals.argmax()]
                fixed=base-floor[chosen].sum(axis=0)
                for r in rows.itertuples():
                    menu=hidden[chosen].reshape(-1,32*r.unit,3)
                    answers=y[7:].reshape(6,128)[chosen].reshape(-1,32*r.unit)
                    # Re-evaluate all unpaid scalars at all candidate values.
                    dist=abs(menu[:,:,:,None]-menu[:,:,None,:])
                    absent=pair(dist[..., [p]]-dist).min(axis=2).sum(axis=1)
                    path=[fixed]
                    for model,z in zip(menu,answers,strict=True):
                        cost=abs(model-z[:,None]).sum(axis=0)
                        path.append(path[-1]+pair(cost[p]-cost))
                    separate_depth=None
                    revealed=pair(dist[..., [p]]-dist).sum(axis=1)
                    for d,score in enumerate(path):
                        current=(score+absent[d:].sum(axis=0)).min(axis=1)
                        j=int(current.argmax())
                        assert j==int(r.fixed[d])
                        full=score+revealed[d:].sum(axis=0)
                        high=full[np.arange(3),np.arange(3)].min(axis=1)
                        if separate_depth is None and all(high[a]<current[j] or
                            (high[a]==current[j] and a>j) for a in range(3) if a!=j):
                            separate_depth=d
                    assert separate_depth is not None and separate_depth>=r.paid
                    key=f"{r.group}/{cap}/{r.unit}"
                    separate_cost[key]=separate_cost.get(key,0)+r.unit*separate_depth
                    assert int(r.fixed[-1])==r.action and r.lower==r.upper<=r.paid
                    initial=static.loc[(name,t,cap)]
                    assert (initial.status=="invariant")==(r.lower==0) and initial.measured==r.action
                    assert invariant(menu[r.lower:].reshape(-1,3),path[r.lower],r.action)
                    if r.lower:
                        mixed+=int(check_transcripts(menu[r.lower-1:],path[r.lower-1],p)=="mixed")
                    for d in range(r.paid+1):
                        left=menu[d:].reshape(-1,3)
                        cost=abs(left-left[:,[0]]).sum(axis=0)
                        zero_winner=int((path[d]+pair(cost[p]-cost)).min(axis=1).argmax())
                        assert invariant(left,path[d],zero_winner,weighted=False)==(d==r.paid)

                    actual=np.mean(abs(f-y[...,None]),axis=(0,1))/1000
                    later=np.mean(((f-future[...,None]).astype(float)/1000)**2,axis=(0,1))
                    np.testing.assert_allclose(actual,[r.mae0,r.mae1,r.mae2],rtol=2e-12)
                    np.testing.assert_allclose(later,[r.mse0,r.mse1,r.mse2],rtol=2e-12)
                    count+=1
    return dict(decisions_and_minimum_depths=count,needed_mixed_transcript=mixed,separate_bound_units=separate_cost)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path,default=ROOT/"data/act5_acquisition")
    raw=parser.parse_args().raw
    result=dict(theory=theorem(),frequency=act5("screen",raw),layout=act5("layout",raw))
    (OUT/"forecast_suffix_check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)
