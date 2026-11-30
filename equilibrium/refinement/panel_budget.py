"""Replay the frozen port panels and calculate budgets from each starting box."""
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from decision import candidates, decision, width_plan
from multigoal import operator, panel_query
from physical import task
from propose import problem, proposals
from qualify import coercivity, intervals, risk
from validation import Validator

here = Path(__file__).resolve().parent
prior = {(r['seed'],r['g']): r for r in json.loads(Path('equilibrium/results/panel.json').read_text())
         if r['method']=='operator'}
rows = []
for seed in range(86000,86032):
    start,cpu = perf_counter(),process_time()
    family = ('iid','clamp','localized','load')[seed%4]
    cat,s,_ = problem(12,seed,family,count=96)
    cat.lam = coercivity(cat)
    item = proposals(seed,family,'galerkin',12,[12],count=96)[0]
    ref = item['rho']
    validator = Validator(12,s)
    rng = np.random.default_rng(seed+170000)
    bank = [operator(cat,1e-9+(1-1e-9)*ref**3)]
    goals = []
    for g in range(8):
        frac = .025*(g%3)
        rho = (1-frac)*ref + frac*np.roll(ref,1+int(rng.integers(0,11)))
        z = task(seed*16+g,1+g%2)
        k = (1,4,8)[g%3]
        jj = validator.band_values(rho,cat.maps,z)
        target = risk(jj,k)*(1.01,.99,1.05,.95)[g%4]
        young = cat.maps*(1e-9+(1-1e-9)*rho**3)
        inv = 1/young
        scale = np.sqrt(inv.max(axis=1)/cat.lam)
        starts = [intervals(w.specialize(z),young,inv,scale,'transport') for w in bank]
        lo = np.maximum.reduce([b[0] for b in starts])
        hi = np.minimum.reduce([b[1] for b in starts])
        pending = np.ones(len(jj),dtype=bool)
        cap = int(candidates(lo,hi,pending,k,target).sum())
        plan = 0 if decision(lo,hi,k,target) is not None else len(width_plan(lo,hi,k,.009*target))
        yes,seen,(a,b),ll,hh,bank = panel_query(cat,rho,z,k,target,bank,'width',True)
        prev = prior[seed,g]
        assert np.array_equal(lo,a) and np.array_equal(hi,b)
        assert yes==prev['yes']==(risk(jj,k)<=target) and len(seen)==prev['seen'] and len(seen)<=cap
        assert np.max(ll/jj-1)<2e-7 and np.max(1-hh/jj)<2e-7
        goals.append(dict(g=g,k=k,yes=yes,seen=seen,budget=cap,plan=plan,
                          truth=risk(jj,k),target=target))
    rows.append(dict(seed=seed,family=family,goals=goals,coarse=item['coarse']+cat.solves,
                     audit_factors=8*96,cpu=process_time()-cpu,elapsed=perf_counter()-start))
(here/'panel_budgets.json').write_text(json.dumps(rows,allow_nan=False))
print('PASS: reproduced all 256 archived port decisions and query counts within their initial eligibility budgets.')
