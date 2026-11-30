"""Which objective bounds are actually available to the deployment caller?"""
from pathlib import Path
import json,numpy as np
from holdout import ROOT
rows=[json.loads((ROOT/f'{seed}.json').read_text()) for seed in range(82000,82128)]
out=[]
for gen in ['galerkin','learn','working']:
    for m in ['transport','direct','single']:
        for unit,budgets in [('seconds',[.08,.12,.18,.3]),('fine',[4,8,16,48,96])]:
            for cap in budgets:
                ratios=[]
                actual=[]
                for r in rows:
                    elapsed=r['setup']
                    nf=0
                    best=np.inf;truth=np.inf
                    for q in r['generators'][gen]:
                        d=q['checks'][m]
                        elapsed+=d['seconds'];nf+=d['solves']
                        if (unit=='seconds' and elapsed+q['online']>cap) or (unit=='fine' and (nf>cap or q['coarse']>512)):
                            break
                        if q['connected'][0] and q['volume']<=.430001 and d['upper'] is not None and d['upper']<best:
                            best=d['upper']
                            truth=q['truth']
                        # Continuing after first acceptance here measures an
                        # anytime objective frontier and charges every check.
                    if np.isfinite(best):
                        ref=r['target']/1.08
                        ratios.append(best/ref)
                        actual.append(truth/ref)
                out.append(dict(generator=gen,judge=m,unit=unit,cap=cap,n_with_certificate=len(ratios),n=128,
                                hits=sum(v<=1.08+1e-12 for v in ratios),median_upper=float(np.median(ratios)) if ratios else None,
                                median_full_audit_of_selected=float(np.median(actual)) if actual else None))
Path('equilibrium/results/verified_frontier.json').write_text(json.dumps(out,indent=1))
