"""Exact certificates for universal lower-tail reuse on rounded Darcy records."""
import json
from functools import lru_cache
from time import process_time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat, csr_matrix, eye, kron, vstack
from scipy.sparse.csgraph import maximum_flow

from development import section
from physics import HERE, Plenum
from service import volume
from strip_model import COLUMNS, GROUP, N

Q = 2**20
D = 2**28
M = N+1
which_group = np.repeat(np.arange(len(COLUMNS)), list(map(len,COLUMNS)))
column = np.concatenate(COLUMNS)
allocation_count = len(column)
sums = (np.arange(len(COLUMNS))[:,None] == which_group).astype(int)
incidence = ((np.arange(M)[:,None]==column) | (np.arange(M)[:,None]==column+1)).astype(int)


def integer_vector(values, total):
    """Round a nonnegative vector to integer entries with the specified sum."""
    raw = np.maximum(0.,np.asarray(values))
    scaled = raw*(total/raw.sum())
    floor = np.floor(scaled).astype(np.int64)
    remainder = total-int(floor.sum())
    assert 0<=remainder<=len(values)
    order = np.argsort(-(scaled-floor),kind='stable')
    floor[order[:remainder]] += 1
    return floor


def balanced_parities(mass):
    # Even and odd scenario indices always each receive mass 1.
    # In units of 1/(16*17), the parity-uniform loads are 16 and 17.
    targets = np.where(np.arange(M)%2==0,16,17)
    capacity = 16*17*mass
    desired = []
    last = 0
    for load in targets[:-1]:
        last = int(load)-last
        desired.append(last*Q)
    assert last==targets[-1] and sum(desired)==sum(capacity)
    g = len(COLUMNS)
    end = 1+g+N
    graph = np.zeros((end+1,end+1),dtype=np.int64)
    graph[0,1:g+1] = capacity
    graph[1+which_group,1+g+column] = Q*16*17
    graph[1+g:end,end] = desired
    network = maximum_flow(csr_matrix(graph),0,end)
    if network.flow_value!=sum(capacity):
        return None
    assignment = np.asarray(network.flow.toarray()[1+which_group,1+g+column]).ravel()
    assert np.array_equal(sums@assignment,capacity)
    assert np.array_equal(incidence@assignment,Q*targets)
    return assignment.tolist()


@lru_cache(maxsize=2)
def program_matrices(count):
    repeated = vstack([csr_matrix(incidence)]*count)
    intercepts = kron(eye(count),np.ones((M,1)))
    inequality = bmat([[repeated,-intercepts,-eye(count*M)]],format='csr')
    groups = bmat([[csr_matrix(sums),csr_matrix((len(COLUMNS),count*(1+M)))]],format='csr')
    limits = [(0,None)]*allocation_count+[(None,None)]*count+[(0,None)]*(count*M)
    return inequality,groups,limits


def optimize(mass, tails, background=None):
    count = len(tails)
    inequality,groups,limits = program_matrices(count)
    obj = np.r_[np.zeros(allocation_count),tails,np.ones(count*M)]
    rhs = np.zeros(count*M) if background is None else -np.tile(background/Q,count)
    solution = linprog(obj,A_ub=inequality,b_ub=rhs,A_eq=groups,b_eq=mass/Q,
                       bounds=limits,method='highs',options={'primal_feasibility_tolerance':1e-9,
                                                             'dual_feasibility_tolerance':1e-9})
    assert solution.success,solution.message
    return solution.x[:allocation_count],-solution.ineqlin.marginals.reshape(count,M)


def separate_upper(mass, shares, k):
    weights = np.zeros(allocation_count,dtype=np.int64)
    for g,q in enumerate(mass):
        ids = which_group==g
        weights[ids] = integer_vector(shares[ids],D)*q if q else 0
    assert np.array_equal(sums@weights,D*mass)
    return int(np.sort(incidence@weights)[-k:].sum()),weights


def verify_gap(mass, allocations, z):
    assert allocations.shape==(N,allocation_count) and z.shape==(N,M)
    assert allocations.min()>=0 and np.all(allocations@sums.T==D*mass)
    assert z.min()>=0 and z.max()<=D and np.array_equal(z.sum(axis=1),D*np.arange(1,M))
    separate = sum(int(np.sort(incidence@a)[-k:].sum()) for k,a in enumerate(allocations,1))
    weights = z.sum(axis=0)@incidence
    joint = sum(int(q)*int(weights[which_group==g].min()) for g,q in enumerate(mass))
    return joint-separate


def certificate(mass):
    uniform = balanced_parities(mass)
    if uniform is not None:
        return dict(outcome='yes',parity_assignment=uniform)
    allocations = [separate_upper(mass,optimize(mass,[k])[0],k)[1] for k in range(1,M)]
    _,z = optimize(mass,list(range(1,M)))
    dual = np.array([integer_vector(np.clip(row,0.,1.),D*k) for k,row in enumerate(z,1)])
    # Enforce hypersimplex capacities exactly even at an LP tolerance boundary.
    for k,row in enumerate(dual,1):
        row[:] = np.minimum(row,D)
        missing = int(D*k-row.sum())
        for j in np.argsort(-(D-row)):
            add = min(missing,int(D-row[j]))
            row[j]+=add
            missing-=add
            if not missing:
                break
    gap = verify_gap(mass,np.array(allocations),dual)
    return dict(outcome='no' if gap>0 else 'unresolved',gap_numerator=gap,
                gap_denominator=Q*D,allocations=[v.tolist() for v in allocations],dual=dual.tolist())


def main():
    cpu = process_time()
    solver = Plenum()
    rows = []
    for core in ('berea','bei'):
        raw = volume(core)
        for i in range(16):
            if process_time()-cpu>350:
                rows.append(dict(core=core,i=i,outcome='unresolved',reason='CPU cap'))
                continue
            a,meta = section(raw,core,i)
            c,en = solver.solve(a)
            fraction = np.bincount(GROUP,weights=en/c,minlength=len(COLUMNS))
            mass = integer_vector(fraction,Q)
            result = certificate(mass)
            rows.append(dict(core=core,i=i,hash=meta['hash'],mass=mass.tolist(),
                             rounding_l1=float(abs(fraction-mass/Q).sum()),**result))
            print(core,i,result['outcome'],flush=True)
    data = dict(Q=Q,D=D,cpu_s=process_time()-cpu,rows=rows)
    tmp = HERE/'overlap-records.tmp'
    tmp.write_text(json.dumps(data,separators=(',',':'))+'\n')
    tmp.replace(HERE/'overlap-records.json')


if __name__=='__main__':
    main()
