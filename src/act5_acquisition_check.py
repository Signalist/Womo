"""Enumerate target breakpoints and replay priced ACT5 decisions from publisher arrays."""
import argparse
import csv
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/icml"
Q = 10


def pair(g,s=1):
    return Q*g[..., :,None] - s*g[...,None,:]


def exhaustive():
    rng = np.random.default_rng(801547)
    trials = covered = shared_covered = 0
    for size in (2,3,4):
        for rep in range(9):
            forecasts = rng.integers(-2,3,(3,size))
            p = rep%size
            known = rng.integers(-2,1,size)
            known[p]=0
            values = list(product(range(-3,4),repeat=3))
            errors = abs(np.array(values)[:,:,None]-forecasts[None]).sum(axis=1)
            gain = known + errors[:,[p]]-errors
            for s in (0,1,5,10):
                pairwise = pair(gain,s)
                surplus = pairwise.min(axis=-1)
                before = surplus.min(axis=0)
                for sites in ((0,),(0,1),(0,1,2)):
                    options,classes = np.unique(np.array(values)[:,sites],return_inverse=True,axis=0)
                    conditional = np.full((len(options),size),np.iinfo(np.int64).max)
                    np.minimum.at(conditional,classes,surplus)
                    upper = []
                    for a in range(size):
                        key = np.all(options==forecasts[list(sites),a],axis=1)
                        upper.append(conditional[key,a].item())
                    np.testing.assert_array_equal(upper,conditional.max(axis=0))
                    conditional_pair = np.full((len(options),size,size),np.iinfo(np.int64).max)
                    np.minimum.at(conditional_pair,classes,pairwise)
                    j = before.argmax()
                    challengers = [a for a in range(size) if a!=j]
                    joint = []
                    for a in challengers:
                        diffs = conditional_pair[:,a,:,None]-conditional_pair[:,j,None,:]
                        bound = diffs.max(axis=0).min(axis=0).max()
                        assert (conditional[:,a]-conditional[:,j]).max()<=bound<=upper[a]-before[j]
                        joint.append(bound)
                    if max(joint)<0:
                        assert (conditional.argmax(axis=1)==j).all()
                        shared_covered+=1
                    if np.delete(upper,j).max()<before[j]:
                        assert (conditional.argmax(axis=1)==j).all()
                        covered+=1
                    trials+=1
    return dict(exhaustive_cases=trials,strict_screen_cases=covered,shared_answer_screen_cases=shared_covered)


def observation_gain(menu,y,p):
    err = abs(menu-y[...,None]).sum(axis=-2)
    return err[..., [p]]-err


def geometry(free,common,hidden):
    loss = abs(free-common[:,None]).sum(axis=0)
    p = int(loss.argmin())
    g = loss[p]-loss
    gains = []
    floors = []
    for z in range(3):
        gap = abs(hidden-hidden[...,[z]])
        diff = gap[...,[p]]-gap
        gains.append(diff.sum(axis=1))
        floors.append(pair(diff))
    # Here every issued scalar is tried as the true unpaid value, before sums over electrodes.
    floor = np.minimum.reduce(floors).sum(axis=1)
    coherent = np.stack(gains,axis=1)
    return p,g,floor,coherent


def read_source(file):
    a = loadmat(file,variable_names=["frame_voltage"])["frame_voltage"]
    return np.rint(a.real*1e9).astype(np.int64)


def window(a,t):
    hist = a[...,t:t+8]
    models = np.stack([hist[...,-1], hist[...,-4:].mean(axis=-1),hist.mean(axis=-1)],axis=-1)
    f = np.rint(models).astype(np.int64).transpose(1,0,2)
    target = a[...,t+8].T
    future = a[...,t+12].T
    return f,target,future


def reread(path,summary,record,rows,phase):
    budgeted = phase in ("screen","layout")
    starts = sorted(set(int(r["start"]) for r in rows))
    source = read_source(path)
    actual_front = np.zeros(7,dtype=np.int64)
    ideal_front = actual_front.copy()
    strict = cannot_rule_out_oracle = decisions = 0
    by_time = {(int(r["start"]),int(r.get("cap",1))):r for r in rows}
    for t in starts:
        f,target,future = window(source,t)
        hidden = f[7:].reshape(6,-1,3)
        p,g,lower,exposures = geometry(f[:7].reshape(-1,3),target[:7].reshape(-1),hidden)
        base = pair(g)+lower.sum(axis=0)
        obs = observation_gain(hidden, target[7:].reshape(6,-1),p)
        actual = pair(obs)-lower
        hypothetical = pair(exposures)-lower[:,None]
        optimistic = np.stack([hypothetical[:,a,a,:] for a in range(3)],axis=1)
        loss = abs(target[...,None]-f).sum(axis=(0,1))
        mse = np.mean(((f-future[...,None]).astype(float)*.001)**2,axis=(0,1))
        if not budgeted:
            widths = np.sum(abs(hidden-hidden[...,[p]]),axis=1)
            net = g - widths.sum(axis=0) + 2*widths
            switch = int(np.delete(net,p,axis=1).max())
            strict += int(switch<0)
            cannot_rule_out_oracle += int(np.min(np.max(g+widths.sum(axis=0)-2*widths,axis=1))>0)
            r = by_time[t,1]
            assert int(r["most_favorable_guaranteed_switch_gain_nv"])==switch
            for b in range(7):
                subsets = list(combinations(range(6),b))
                def best(delta):
                    if b==0:
                        return base.min(axis=1).max()
                    return (base+delta[np.array(subsets)].sum(axis=1)).min(axis=-1).max()
                actual_front[b]+=best(actual)
                ideal_front[b]+=best(optimistic)
        for b in ((1,2,3,4) if phase=="layout" else (1,4) if budgeted else (1,)):
            r=by_time[t,b]
            assert p==int(r["provisional"])
            bundles = np.array(list(combinations(range(6),b)))
            after = base + hypothetical[bundles].sum(axis=1)
            ranks = after.min(axis=-1).max(axis=-1).sum(axis=-1)
            choice = ranks.argmax()
            ids = bundles[choice]
            if budgeted:
                assert sum(1<<int(i) for i in ids)==int(r["mask"])
                j = base.min(axis=-1).argmax()
                cap = np.array([after[choice,i,i].min() for i in range(3)])
                margin = base[j].min()-np.delete(cap,j).max()
                action = (base+actual[ids].sum(axis=0)).min(axis=-1).argmax()
                if phase=="layout":
                    assert 100*margin==int(r["separate_margin"])
                    fixed=base-lower[ids].sum(axis=0)
                    book=hidden[ids].reshape(-1,3)
                    # Integrate the two shared-answer differences directly in distance space.
                    gaps=abs(book[:,:,None]-book[:,None,:])
                    bounds=[]
                    for a in range(3):
                        if a==j:
                            continue
                        bound=np.empty((3,3),dtype=np.int64)
                        for k,l in product(range(3),repeat=2):
                            v=Q*(gaps[:,:,j]-gaps[:,:,a])+gaps[:,:,k]-gaps[:,:,l]
                            bound[k,l]=fixed[a,k]-fixed[j,l]+v.max(axis=1).sum()
                        bounds.append(bound.min(axis=0).max())
                    margin=-max(bounds)
                assert 100*margin==int(r["strict_margin"]) and int(margin>0)==int(r["skipped"])
                assert action==int(r["screened"])==int(r["always_buy"])
                assert int(r["common"])==j
                assert int(r["screened_current_nv"])==loss[action]
                np.testing.assert_allclose(float(r["screened_future_mse_uv2"]),mse[action],rtol=1e-12)
                low = (base+actual[ids].sum(axis=0))[action].min()
                assert 100*low==int(r["purchased_surplus"])
                assert int(r["screened_surplus"])==100*(base[j].min() if margin>0 else low)
                decisions+=1
            else:
                total=3*g+exposures.sum(axis=(0,1))
                mean=(total+3*exposures-exposures.sum(axis=1)[:,None]).max(axis=2).sum(axis=1)
                spread=np.max(hidden,axis=-1).sum(axis=1)-np.min(hidden,axis=-1).sum(axis=1)
                for mode,k in zip(("certificate","mean_gain","spread","first"),(int(ids[0]),mean.argmax(),spread.argmax(),0),strict=True):
                    assert k==int(r[mode+"_packet"])
                    action=(base+actual[k]).min(axis=1).argmax()
                    assert int(r[mode+"_action"])==action
                    assert int(r[mode+"_gain_nv"])==loss[p]-loss[action]
                    np.testing.assert_allclose(mse[action],float(r[mode+"_mse_uv2"]),rtol=1e-12)
                    decisions+=1
    if not budgeted:
        v=summary[record]
        np.testing.assert_array_equal(actual_front*100,v["hindsight_surplus_integer_by_cap"])
        np.testing.assert_array_equal(ideal_front*100,v["optimistic_surplus_integer_by_cap"])
        assert strict==v["windows_ruling_out_even_tied_switch"]
    return decisions,strict,cannot_rule_out_oracle,len(starts)


def main(raw):
    answer=exhaustive()
    for phase in ("cal","test","screen","layout"):
        stem="act5_"+phase if phase in ("screen","layout") else "act5_acquisition_"+phase
        m = json.loads((ROOT/("configs/icml/"+("act5_"+phase if phase in ("screen","layout") else "act5_acquisition")+".json")).read_text())
        with (OUT/(stem+".csv")).open() as f:
            rows=list(csv.DictReader(f))
        summary=json.loads((OUT/(stem+".json")).read_text())
        total=np.zeros(4,dtype=np.int64)
        for name in sorted({r["record"] for r in rows}):
            p=raw/name
            assert sha256(p.read_bytes()).hexdigest()==m["records"][name]["sha256"]
            total+=reread(p,summary,name,[r for r in rows if r["record"]==name],phase)
        decisions,strict,nonvacuous,n=map(int,total)
        answer[phase]=dict(reconstructed_decisions=decisions, windows=n)
        if phase in ("cal","test"):
            answer[phase].update(windows_excluding_tied_switch=strict,
                                 windows_always_permitting_positive_oracle=nonvacuous,
                                 exact_one_packet_ceiling_zero=strict==n and nonvacuous>0)
    (OUT/"act5_acquisition_check.json").write_text(json.dumps(answer,indent=2)+"\n")
    print(answer,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path,default=ROOT/"data/act5_acquisition")
    main(parser.parse_args().raw)
