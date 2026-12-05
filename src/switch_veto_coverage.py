"""Sharp share of current improvement over every arrived window on a fixed paid transcript."""
import argparse
from fractions import Fraction
from itertools import product
import json

import numpy as np
import pandas as pd

from switch_veto import DOMAINS, RESULTS, exact_panel
from veto_panels import simulation_stream, weather_stream


def terms(panel, p, a):
    losses, hidden, scale = panel
    options = []
    for k in range(len(losses)):
        observed = (losses[p]-losses[a],losses[p]-losses[k])
        sites = []
        for line in hidden:
            span = abs(line[p]-line[k])
            sites.append(((-abs(line[p]-line[a]),-span),(span-abs(line[a]-line[k]),span)))
        options.append((observed,sites))
    return options,scale


def witness(options, ratio):
    choices,scale = options
    n,d = ratio.as_integer_ratio()
    best = None
    for (a,b),sites in choices:
        for (x,y),(u,v) in sites:
            if d*x-n*y < d*u-n*v:
                a,b = a+x,b+y
            else:
                a,b = a+u,b+v
        key = (d*a-n*b,-b)
        if best is None or key<best[0]:
            best = (key,Fraction(a,scale),Fraction(b,scale))
    return best[1:]


def maximum_gain(panel,p):
    losses,hidden,scale = panel
    return Fraction(max(losses[p]-v + sum(abs(line[p]-line[k]) for line in hidden)
                        for k,v in enumerate(losses)),scale)


def sharp_share(selected, incumbent_upper):
    """Start at one. Each failed certificate supplies a completion and a smaller attained ratio."""
    share = Fraction(1)
    path = []
    while True:
        value = Fraction(0)
        denom = incumbent_upper
        for options in selected:
            gain, rival = witness(options,share)
            value += gain
            denom += rival
        path.append(str(share))
        if value-share*denom>=0:
            assert value==share*denom
            return share,path,value,denom
        assert denom>0 and 0<=value/denom<share
        share = value/denom


def verify():
    rng = np.random.default_rng(919440)
    counts = interior = multiple = 0
    for _ in range(200):
        selected = []
        incumbent_upper = Fraction(0)
        options = []
        for w in range(3):
            f = rng.integers(-4,5,(3,3))
            obs = rng.integers(-4,5,2)
            p = abs(f[0]-obs[0]).argmin()
            cases = []
            for z in set(f[-1])|{-9,9}:
                loss = abs(f-np.r_[obs,z][:,None]).sum(0)
                cases.append(loss[p]-loss)
            gains = np.asarray(cases)
            safe = np.flatnonzero(gains.min(0)>=0)
            a = int(safe[-1]) if w else p
            panel = exact_panel(f[:2],obs,f[2:],np.array([np.nan]))
            if a==p:
                incumbent_upper += maximum_gain(panel,p)
            else:
                selected.append(terms(panel,p,a))
            options.append([(int(row[a]),int(row.max())) for row in gains])
        ratios = []
        for joint in product(*options):
            n,d = (sum(c) for c in zip(*joint))
            if d:
                ratios.append(Fraction(n,d))
        share,path,_,_ = sharp_share(selected,incumbent_upper)
        assert share == min(ratios,default=Fraction(1))
        interior += 0<share<1
        multiple += len(path)>2
        counts += 1
    assert interior and multiple
    return dict(enumerated_archives=counts,nontrivial_fraction=interior,three_or_more_iterations=multiple)


def evaluate(name):
    t = pd.read_csv(RESULTS/f"switch_veto_{name}_test.csv.gz",float_precision="round_trip")
    stream,_ = weather_stream(True) if name=="weather" else simulation_stream(name,True)
    columns = ("always","paid")
    choices = {k:[] for k in columns}
    kept_upper = dict.fromkeys(columns,Fraction(0))
    earned = dict.fromkeys(columns,Fraction(0))
    unknown_upper = actual_total = actual_reached = Fraction(0)
    offset = 0
    for batch in stream:
        for i in range(len(batch.group)):
            record = t.iloc[offset+i]
            p = int(record.p)
            # Evaluator owns the complete panel. Only the paid subset enters the certificate.
            menu = batch.hidden_f[i]
            observed = np.array([batch.read(i,k) for k in range(len(menu))])
            ordered = np.argsort(-np.ptp(menu,axis=1),kind="stable")[:int(record.depth)]
            paid = np.full(len(menu),np.nan)
            paid[ordered] = observed[ordered]
            panel = exact_panel(batch.free_f[i],batch.free_y[i],menu,paid)
            complete = exact_panel(batch.free_f[i],batch.free_y[i],menu,observed)
            current = maximum_gain(complete,p)
            actual_total += current
            if not record.resolved:
                assert int(record.j)==p
                unknown_upper += maximum_gain(panel,p)
                continue
            actual_reached += current
            losses,_,scale = complete
            for key in columns:
                action = p if key=="paid" and record.paid else int(record.j)
                earned[key] += Fraction(losses[p]-losses[action],scale)
                if action==p:
                    kept_upper[key] += maximum_gain(panel,p)
                else:
                    choices[key].append(terms(panel,p,action))
        offset += len(batch.group)
    assert offset==len(t)
    out = dict(windows=offset,resolved=int(t.resolved.sum()),realized_oracle_on_reached=float(actual_reached),
               realized_oracle_all=float(actual_total),maximum_oracle_on_unresolved=str(unknown_upper))
    for key in columns:
        out[key] = {}
        for scope,extra,actual in (("reached",0,actual_reached),("all",unknown_upper,actual_total)):
            share,steps,gain,denom = sharp_share(choices[key],kept_upper[key]+extra)
            assert share<=earned[key]/actual<=1
            out[key][scope] = dict(sharp=float(share),realized=float(earned[key]/actual),
                                   exact=str(share),witness_gain=str(gain),witness_oracle=str(denom),iterations=len(steps))
            if scope=="reached":
                assert share>=Fraction(9,10)
    (RESULTS/f"switch_veto_{name}_coverage.json").write_text(json.dumps(out,indent=2)+"\n")
    print(name,out["paid"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain",choices=("theory",*DOMAINS))
    name = parser.parse_args().domain
    if name=="theory":
        result = verify()
        (RESULTS/"switch_veto_coverage_check.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result,flush=True)
    else:
        evaluate(name)
