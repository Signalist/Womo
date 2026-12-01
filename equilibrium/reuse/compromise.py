"""Propose primal allocations and supporting weights for the half-strength experiment."""
import gzip
import json
from time import process_time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, eye, hstack, kron, vstack

from compromise_verify import (ALLOCATION, COLS, HERE, M, POINT, Q, UNIT, WEIGHT,
                               bound_record, individual_bounds, verify)
from overlap_records import incidence, sums

GRIDS = (8, 24, 64)


def partition(v, total, cap=None):
    """Round positive proportions to a fixed integer sum, optionally with an entry cap."""
    v = np.maximum(0., np.asarray(v, dtype=float))
    if total == 0:
        return [0]*len(v)
    raw = v*(total/v.sum()) if v.sum() else np.full(len(v),total/len(v))
    if cap is not None:
        raw = np.minimum(raw, cap)
    rounded = np.floor(raw).astype(np.int64)
    remaining = total-int(rounded.sum())
    for j in np.argsort(rounded-raw, kind='stable'):
        add = min(1, remaining) if cap is None else min(1, remaining,cap-rounded[j])
        rounded[j] += add
        remaining -= add
        if remaining == 0:
            break
    if remaining:
        for j in range(len(v)):
            add = remaining if cap is None else min(remaining, cap-rounded[j])
            rounded[j] += add
            remaining -= add
            if remaining == 0:
                break
    assert min(rounded) >= 0 and remaining == 0
    return rounded.tolist()


class Program:
    def __init__(self, row):
        self.mass, self.b = row['mass'], row['background']
        self.columns = row.get('columns', COLS)
        present = np.array([c in subset for full, subset in zip(COLS, self.columns, strict=True) for c in full])
        assert all(tuple(c for c in full if c in subset) == tuple(subset) and subset
                   for full, subset in zip(COLS, self.columns, strict=True))
        self.keep = np.array([q > 0 for q in self.mass])
        self.use = np.repeat(self.keep, list(map(len, self.columns)))
        self.inc = csr_matrix(incidence[:, present][:, self.use])
        self.groups = csr_matrix(sums[self.keep][:, present][:, self.use])
        self.active_mass = np.array(self.mass)[self.keep]/Q
        self.background = np.array(self.b)/Q
        self.lo = self.background.copy()
        self.hi = self.background.copy()
        for q, cols in zip(self.mass, self.columns):
            hits = np.asarray([[j in (c,c+1) for c in cols] for j in range(M)])
            self.lo += q/Q*hits.min(axis=1)
            self.hi += q/Q*hits.max(axis=1)
        self.calls = 0

    def solve(self, tails, target, grid, anchor=None, *, affine=False, inverse_contrast=2, read_bin=None):
        joint = target is not None
        n, kcount = self.inc.shape[1], len(tails)
        # Variables: regional weights, scenario surcharges, thresholds, hinge excesses, regret.
        knots = np.linspace(self.lo,self.hi,grid+1)
        if anchor is not None:
            knots = np.vstack((knots,anchor))
        scale = inverse_contrast
        if np.any(knots >= scale):
            raise ValueError('A tangent touches a singular reciprocal response')
        slopes = scale/(scale-knots)**2
        intercept = -(knots/(scale-knots))**2
        if affine:
            slopes = np.ones((1,M))
            intercept = np.zeros((1,M))
            knots = self.lo[None,:]
        jcost = int(joint)
        hrows = len(knots)*M
        pde = hstack([vstack([diags(s)@self.inc for s in slopes]),-vstack([eye(M)]*len(knots)),
                      csr_matrix((hrows,kcount*(1+M)+jcost))],format='csr')
        hinge = hstack([csr_matrix((kcount*M,n)),vstack([eye(M)]*kcount),
                        -kron(eye(kcount),np.ones((M,1))),-eye(kcount*M),
                        csr_matrix((kcount*M,jcost))],format='csr')
        blocks = [pde,hinge]
        rhs = [(-intercept-slopes*self.background).ravel(),np.zeros(kcount*M)]
        if joint:
            blocks.append(hstack([csr_matrix((kcount,n+M)),eye(kcount),
                                  kron(diags(1/tails),np.ones((1,M))),-np.ones((kcount,1))]))
            rhs.append(target)
        cost = np.zeros(n+M+kcount*(1+M)+jcost)
        if joint:
            cost[-1] = 1
        else:
            cost[n+M] = 1
            cost[n+M+1:] = 1/tails[0]
        eq = hstack([self.groups,csr_matrix((self.groups.shape[0],len(cost)-n))])
        # Free thresholds ensure the dual tail weights sum to one, also for k=M.
        bounds = [(0,None)]*(n+M)+[(None,None)]*kcount+[(0,None)]*(kcount*M)+[(None,None)]*jcost
        if read_bin is not None:
            group, column, low, high = read_bin
            assert 0 <= low <= high <= 1 and self.mass[group] > 0
            index = sum(map(len,self.columns[:group]))+self.columns[group].index(column)
            offset = int(np.count_nonzero(self.use[:index]))
            mass = self.active_mass[int(np.count_nonzero(self.keep[:group]))]
            bounds[offset] = float(low)*mass, float(high)*mass
        self.calls += 1
        sol = linprog(cost,A_ub=vstack(blocks,format='csr'),b_ub=np.concatenate(rhs),
                      A_eq=eq,b_eq=self.active_mass,bounds=bounds,method='highs',
                      options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        if not sol.success:
            raise RuntimeError(sol.message)
        primal = np.zeros(len(self.use))
        primal[self.use] = sol.x[:n]
        x = []
        offset = 0
        for q, cols in zip(self.mass,self.columns):
            x.extend(partition(primal[offset:offset+len(cols)],q*ALLOCATION))
            offset += len(cols)
        dual = -sol.ineqlin.marginals
        lines = np.maximum(0.,dual[:hrows].reshape(-1,M))
        y = self.background+self.inc@sol.x[:n]
        eff = np.divide((lines*slopes).sum(axis=0),lines.sum(axis=0),
                        out=scale/(scale-y)**2,where=lines.sum(axis=0)>1e-12)
        t = [] if affine else np.rint(POINT*np.clip(scale-np.sqrt(scale/eff),0.,1.)).astype(int).tolist()
        z = np.maximum(0.,dual[hrows:hrows+kcount*M].reshape(kcount,M))
        if not joint:
            k = int(tails[0])
            return dict(x=x,t=t,z=partition(z[0],k*WEIGHT,WEIGHT)), y
        prob = partition(dual[-kcount:],WEIGHT)
        mixture = [[int(k),p,partition(w,int(k)*WEIGHT,WEIGHT)] for k,p,w in zip(tails,prob,z) if p]
        return dict(x=x,t=t,mixture=mixture), y


def solve_record(row, deadline):
    base = dict(rock=row['rock'], i=row['i'])
    if row['arms']['full']['decision'] == 'yes':
        record = dict(**base,type='common',lp=0)
    else:
        program = Program(row)
        record = dict(**base,type='fallback')
        anchors = [None]*(M+1)
        best_width = float('inf')
        for grid in GRIDS:
            if process_time() >= deadline:
                record['reason'] = 'CPU cap'
                break
            try:
                individual, targets = [], []
                for i in range(M):
                    cert, anchors[i] = program.solve(np.array([i+1]),None,grid,anchors[i])
                    individual.append(cert)
                    bounds = individual_bounds(row['mass'],row['background'],i+1,cert)
                    targets.append(sum(bounds)/(2*UNIT))
                joint, anchors[M] = program.solve(np.arange(1,M+1),targets,grid,anchors[M])
                candidate = dict(**base,type='optimized',individual=individual,joint=joint,grid=grid)
                bounds, _ = bound_record(row,candidate)
                width = bounds[1]-bounds[0]
                if width < best_width:
                    record, best_width = candidate, width
                if best_width <= UNIT//10**6:
                    break
            except (RuntimeError,ArithmeticError) as exc:
                record['reason'] = str(exc)
        record['lp'] = program.calls
    record['bounds'], record['tail_bounds'] = bound_record(row,record)
    record['resolved'] = record['bounds'][1]-record['bounds'][0] <= UNIT//10**6
    return record


def main():
    start = process_time()
    rows = json.loads((HERE/'taper.json').read_text())['rows']
    result = []
    for row in rows:
        result.append(solve_record(row,start+1060))
        if row['i'] == 15:
            print(row['rock'],sum(r['resolved'] for r in result[-16:]),'resolved, CPU',process_time()-start,flush=True)
    assert sum(r['lp'] for r in result) <= 12500
    data = dict(cpu_s=process_time()-start,rows=result)
    out = gzip.compress(json.dumps(data,separators=(',',':')).encode(),compresslevel=6,mtime=0)
    assert len(out) <= 24*1024**2
    (HERE/'compromise.json.gz').write_bytes(out)
    verify()


if __name__ == '__main__':
    main()
