"""Discover finite same-region switch witnesses before their exact proof."""
from itertools import combinations
from time import process_time

import numpy as np
from scipy.optimize import linprog


TIMES = np.linspace(0, 1, 17)
MASSES = (1/6, 1/4, 1/3, 2/5, 1/2, 3/5, 2/3, 3/4, 5/6)
TOL = 0.0006522
NEAR = 1e-9


def inverses(matrix):
    rows = np.array(list(combinations(range(len(matrix)), matrix.shape[1])))
    block = matrix[rows]
    keep = abs(np.linalg.det(block)) > NEAR
    return rows[keep], np.linalg.inv(block[keep])


def vertices(matrix, rhs, patterns):
    rows, inv = patterns
    coords = np.einsum('rij,trj->tri', inv, rhs[:, rows])
    fits = np.all(coords @ matrix.T <= rhs[:, None, :] + NEAR, axis=2)
    return coords, fits


def geometry(columns, read):
    head = list(columns)
    offsets = np.zeros((2, 5))
    fixed = np.zeros(5)
    reply = fixed.copy()
    others = head[:3].copy()
    others.remove(read)
    fixed[head.index(others[-1])] = 1
    reply[head.index(read)] = 1
    reply[head.index(others[-1])] = -1
    offsets[0, head.index(others[0])] = 1
    offsets[0, head.index(others[1])] = -1
    offsets[1, 3:] = [1, -1]
    foot = np.unique([[int(j in (c, c+1)) for c in head] for j in range(max(head)+2)],axis=0)
    remote_end = np.array([0,0,0,0,1])
    matrix = np.r_[foot @ offsets.T, [[-1,0],[0,-1],[1,0],[0,1]]]
    wp = np.c_[matrix, np.r_[np.full(len(foot), -1), np.zeros(4)]]
    pair = inverses(matrix)
    triple = inverses(wp)
    return foot @ fixed, foot @ reply, foot @ remote_end, matrix, wp, pair, triple


def agreements(case, q):
    fixed, slope, remote, matrix, peak, pairs, triples = case
    r = 1-q
    t = TIMES
    off = -q*(fixed[None,:]+t[:,None]*slope[None,:])-r*remote[None,:]
    bound = np.c_[off, t*0, t*0, q*(1-t), r+t*0]
    xyz, good = vertices(peak,bound,triples)
    opt = np.where(good,xyz[:,:,2],np.inf).min(axis=1)
    h = 2-2/(1/(1-opt/2)+TOL)
    bound[:, :len(fixed)] += h[:,None]
    xy, good = vertices(matrix,bound,pairs)
    assert good.any(axis=1).all()
    lo = np.where(good[:,:,None],xy,np.inf).min(axis=1)
    hi = np.where(good[:,:,None],xy,-np.inf).max(axis=1)
    local = max(lo[:-1,0]/(1-t[:-1])) <= min(hi[:-1,0]/(1-t[:-1])) + NEAR
    shape = np.c_[1-t,t]
    other = linprog([0,0], A_ub=np.r_[shape,-shape],
                    b_ub=np.r_[hi[:,1]+NEAR,-lo[:,1]+NEAR], bounds=(0,r),
                    method='highs').success
    return bool(local), other


def main():
    start = process_time()
    layouts, tests, findings = 0,0,0
    for size in (5,6,7):
        for occupied in combinations(range(size),5):
            if occupied[0]!=0 or occupied[-1]!=size-1:
                continue
            for queried in combinations(occupied,3):
                remote = tuple(c for c in occupied if c not in queried)
                if (queried,remote) > (tuple(sorted(size-1-i for i in queried)),
                                       tuple(sorted(size-1-i for i in remote))):
                    continue
                layouts += 1
                cases = [geometry(queried+remote, read) for read in queried]
                for q in MASSES:
                    outcomes = {read:agreements(case,q) for read,case in zip(queried,cases,strict=True)}
                    tests += len(outcomes)
                    if (True,False) in outcomes.values() and (False,True) in outcomes.values():
                        print('switch',queried,remote,q,outcomes,flush=True)
                        findings += 1
    cpu = process_time()-start
    assert cpu<120
    print(layouts,tests,findings,f'{cpu:.3f}',flush=True)


if __name__=='__main__':
    main()
