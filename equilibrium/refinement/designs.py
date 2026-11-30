"""Fresh uniform-first, actually stopped design runs with independent field audits."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from judge import DecisionJudge
from loop import connection
from majorize import MajorPolicy
from prepare import get_constant
from propose import problem, proposals
from qualify import Judge, risk
from validation import Validator

HERE = Path(__file__).resolve().parent
CHECKS = (1, 5, 10, 16, 24, 36, 48)
METHODS = ('direct', 'single', 'transport', 'field_width', 'field_plan')


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def lift(rho):
    return rho.reshape(12,24).repeat(2,0).repeat(2,1).ravel()


def ticket(i):
    started, cpu = perf_counter(), process_time()
    seed = 94000+i
    family = ('iid','load','clamp','localized')[(i//2)%4]+('-worst' if i%2 else '')
    c,s,k = problem(24,seed,family)
    validator = Validator(24,s)
    references, checkpoints = [], {}
    coarse = 0
    for kind,steps,points in [('galerkin',65,(1,25,45,65)),('working',65,(1,25,45,65)),
                             ('galerkin',48,CHECKS)]:
        items = proposals(seed,family,kind,steps,points)
        coarse += items[-1]['coarse']
        for item in items:
            st = item['step']
            if kind=='working' and st==1:
                continue
            values = validator.band_values(lift(item['rho']),c.maps,c.Z)
            record = dict(step=st, feasible=bool(item['connected'][0] and item['volume']<=.430001),
                          volume=item['volume'], values=values.tolist(), truth=risk(values,k),
                          density=digest(item['rho']))
            if steps==48:
                checkpoints[st] = record
            else:
                references.append(dict(kind=kind,**record))
    target = 1.08*min(v['truth'] for v in references if v['feasible'])
    rows = {}
    for m in np.random.default_rng(560000+seed).permutation(METHODS):
        start = perf_counter()
        c,s,k = problem(24,seed,family)
        if m!='direct':
            c.lam = get_constant(c,Path('equilibrium/results/mesh_constants.json'))
        cc,_,_ = problem(12,seed,family)
        policy = MajorPolicy('galerkin',k)
        judge = DecisionJudge(m,diagnostics=False) if m.startswith('field') else Judge(m)
        x = np.full(cc.n,.43)
        trace = []
        for step in range(1,49):
            _,ids,_,nx,_ = policy.run(cc,x)
            if step in CHECKS:
                rho = cc.modulus(x)[0]
                feasible = bool(connection(rho,12,s)[0] and rho.mean()<=.430001)
                yes,lo,hi = False,None,None
                if feasible:
                    order = np.r_[ids,np.setdiff1d(np.arange(48),ids)]
                    if m.startswith('field'):
                        yes,lo,hi,_ = judge.check(c,lift(rho),k,target,first=int(order[0]))
                    else:
                        yes,lo,hi,_ = judge.check(c,lift(rho),k,target,order)
                trace.append((step,rho,feasible,yes,lo,hi))
                if yes:
                    break
            x = nx
        elapsed = perf_counter()-start
        # All validation, hashes and logging happen after stopping the clock.
        max_error = 0.
        for st,rho,feasible,answer,lo,hi in trace:
            ref = checkpoints[st]
            assert digest(rho)==ref['density'] and feasible==ref['feasible']
            assert answer is not None and answer==(feasible and ref['truth']<=target)
            if lo is not None:
                jj=np.array(ref['values'])
                err=max(np.max(lo/jj-1),np.max(1-hi/jj))
                assert err<2e-7
                max_error=max(max_error,float(err))
        rows[str(m)] = dict(step=step, accepted=bool(yes), seconds=elapsed,
                            capped=min(.3,elapsed) if yes else .3, fine=c.solves, coarse=cc.solves,
                            fine_rhs=c.rhs,coarse_rhs=cc.rhs,checked=[t[0] for t in trace],
                            max_error=max_error)
    assert len({(r['step'],r['accepted']) for r in rows.values()})==1
    return dict(seed=seed,family=family,k=k,target=target,references=references,
                checkpoints=checkpoints,checks=rows,audit_fine=48*(len(references)+len(checkpoints)),
                audit_coarse=coarse,elapsed=perf_counter()-started,cpu=process_time()-cpu)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=HERE)
    folder = parser.parse_args().output_dir
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder/'test_designs.json'
    rows = json.loads(dest.read_text()) if dest.exists() else []
    assert [r['seed'] for r in rows]==list(range(94000,94000+len(rows)))
    for i in range(len(rows),64):
        rows.append(ticket(i))
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows,allow_nan=False))
        tmp.replace(dest)
        if i%4==3:
            print(rows[-1]['seed'],flush=True)
