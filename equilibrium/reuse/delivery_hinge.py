"""Fit a shared continuous two-piece allocation on the known reservoir crossing."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, hstack

from absolute import shares, tail_costs
from affine_panel_check import parents
from affine_transfer import cases
from compromise import Program, partition
from compromise_verify import ALLOCATION, Q, UNIT
from delivery_pump import dual_lower
from fixed_geometry import nominal_field
from pressure_gap import HERE
from read_one import LIMIT, MENU, condition
from read_one_precision import native
from read_one_study import write
from reply_unrounded import Independent, N, Plenum, cases as fields
from reveal import BETA, cover
from reveal_check import verify_rule


def weights_at(s,m,q):
    if s<=m:
        return np.array([1-s/m,s/m,0.])
    return np.array([0.,(q-s)/(q-m),(s-m)/(q-m)])


def fit(row,loc,hinge,targets,budget):
    q = row['mass'][loc[0]]
    knots = [0,hinge,q]
    nodes = [condition(row,loc,s) for s in knots]
    program = Program(nodes[0])
    inc = program.inc.toarray()
    n = inc.shape[1]
    eq = hstack([block_diag([program.groups]*3),csr_matrix((3*program.groups.shape[0],1))])
    masses = [np.asarray(node['mass'])[program.keep]/Q for node in nodes]
    rhs = np.concatenate(masses)
    sizes = np.asarray(program.groups.sum(axis=1)).ravel().astype(int)
    alloc = np.stack([np.repeat(m/sizes,sizes) for m in masses])
    backgrounds = np.asarray([node['background'] for node in nodes])/Q
    cuts, bounds = [], []
    lp = 0
    value = 0.
    for _ in range(80):
        ys = alloc@inc.T+backgrounds
        for s,lower in targets.items():
            t = weights_at(s,hinge,q)
            y = t@ys
            order = np.argsort(-y,kind='stable')
            for k in (1,2):
                idx = order[:k]
                z = y[idx]
                score = np.mean(z/(2-z))
                if score-lower[k-1] <= value+2e-10:
                    continue
                slope = 2/(2-z)**2/k
                gradient = slope@inc[idx]
                cuts.append(np.r_[np.outer(t,gradient).ravel(),-1.])
                bounds.append(lower[k-1]-score+slope@(z-(t@backgrounds)[idx]))
        if not cuts or (lp and max(np.asarray(cuts)@np.r_[alloc.ravel(),value]-bounds)<=1e-9):
            break
        if budget['lp']>=budget['max_lp'] or process_time()-budget['start']>=budget['cpu_cap']:
            break
        result = linprog(np.r_[np.zeros(3*n),1.],A_ub=csr_matrix(cuts),b_ub=bounds,
                         A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs',
                         options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert result.success,result.message
        alloc,value = result.x[:-1].reshape(3,n),result.x[-1]
        lp += 1
        budget['lp'] += 1
    endpoints = []
    for x,node in zip(alloc,nodes,strict=True):
        values,offset = [],0
        for keep,m,cols in zip(program.keep,node['mass'],node['columns'],strict=True):
            if not keep:
                values.extend([0]*len(cols))
                continue
            block = np.maximum(0,x[offset:offset+len(cols)])
            values.extend(partition(block if block.sum() else np.ones(len(cols)),m*ALLOCATION))
            offset += len(cols)
        assert offset==n
        endpoints.append(values)
    return knots,endpoints,lp


def run(path):
    budget = dict(start=process_time(), lp=0, max_lp=2500, cpu_cap=120)
    key = ('reservoir','Tarbert','24',41)
    row = next(r for *ident,r in cases() if tuple(ident)==key)
    loc = MENU[41]
    q = row['mass'][loc[0]]
    _,archive = parents()[key[:3]]
    knots = sorted(map(int,archive['41']['refs']))
    targets, witnesses = {}, {}
    for s in sorted(set(knots)|{i*q//16 for i in range(17)}):
        sub=condition(row,loc,s)
        m = [F(v,Q) for v in sub['mass']]
        b = [F(v,Q) for v in sub['background']]
        program=Program(sub)
        lower, upper = [],[]
        for k in (1,2):
            alt,_=program.solve(np.array([k]),None,32)
            lower.append(dual_lower(sub,m,b,k,alt)/UNIT)
            upper.append(tail_costs([BETA*y for y in shares(sub,alt['x'])])[k-1])
        targets[s],witnesses[s] = lower,upper
        budget['lp'] += program.calls
    mat=next(a for p,site,i,a,*_ in fields() if (p,site,i)==key[:3])
    raw={name:native(nominal_field(engine,mat)[1],None)
         for name,engine in [('head',Independent(N)),('flow',Plenum())]}
    rules=[]
    for hinge in knots[1:-1]:
        nodes,ends,lp=fit(row,loc,hinge,targets,budget)
        ys=[shares(condition(row,loc,s),x) for s,x in zip(nodes,ends,strict=True)]
        worst=(0,None,None)
        for s,other in witnesses.items():
            side=int(s>hinge)
            a,b=nodes[side:side+2]
            t=F(s-a,b-a)
            hits=[BETA*((1-t)*u+t*v) for u,v in zip(ys[side],ys[side+1],strict=True)]
            for k,cost in zip((1,2),tail_costs(hits)[:2],strict=True):
                loss=int(UNIT*(cost-other[k-1]))
                if loss>worst[0]:
                    worst=(loss,s,k)
        rule=dict(knots=nodes,endpoints=ends,tails=[1,2],fit_lps=lp,probe=worst)
        if worst[0] <= LIMIT:
            cells=[]
            for side in range(2):
                parts=cover(row,loc,ends[side:side+2],[1,2],budget,LIMIT,7,span=nodes[side:side+2])
                if parts is None:
                    cells=[]
                    break
                cells.extend(parts)
            if cells:
                rule.update(cells=cells,upper=max(p['cap'] for c in cells for p in c['proofs']))
                rule['checked']={label:verify_rule(row,loc,rule,field)[1]
                                 for label,field in [('digital',None),*raw.items()]}
        rules.append(rule)
    elapsed=process_time()-budget['start']
    assert elapsed < 120 and budget['lp']<=2500
    write(path,dict(location=key,rules=rules,lp=budget['lp'],seconds=elapsed))
    print([(r['knots'][1],r['probe'],r.get('checked')) for r in rules],budget['lp'],round(elapsed,2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'delivery-hinge.json.gz')
    run(p.parse_args().out)
