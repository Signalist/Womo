"""Test a one-solve spectral pressure enclosure against classical qualification."""
import argparse
from collections import defaultdict
import csv
from time import perf_counter_ns, process_time

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded

from fixed_geometry import MASK, darcy
from heldout_pressure_acceptance import CAPS, records
from pair_transfer import Independent, Plenum
from pressure_gap import HERE, read

GAMMA = .5
GUARD = 1e-8
METHODS = ('direct','field','cg','moments')
ABLATION = METHODS+('twomoment','progressive')
OUTPUT = HERE/'heldout-pressure-moments.csv'


def moments_interval(first, second, third, gamma=GAMMA):
    pivot = 1-first
    cross = first-second
    remainder = second-third-cross*cross/pivot
    lower = 1/pivot
    if remainder > 1e-15:
        lower += (second-first*first)**2/(pivot*pivot*remainder)
    upper = 1+first/(1-gamma)
    w = gamma*first-second
    v = gamma*second-third
    if w-v > 1e-15 and w >= 0:
        upper -= w*w/((1-gamma)*(w-v))
    # In a near-degenerate finite-precision case the nominal trial is still safe.
    if lower > upper+GUARD:
        lower = 1/pivot
    return lower,upper



def two_moment_interval(first, second, gamma=GAMMA):
    lo = 1+first*first/(first-second) if first-second>1e-15 else 1/(1-first)
    t = gamma-first
    denom = t-gamma*first+second
    hi = 1/(1-gamma)
    if denom>1e-15 and t>=0:
        hi -= t*t/((1-gamma)*denom)
    return lo,hi


def diagonal_controls():
    for atoms,weights,sharp in (([0],[1],'both'), ([.4],[1],'both'),
                                ([0,.5],[.4,.6],'both'), ([.1,.4],[.3,.7],'lower'),
                                ([0,.22,.5],[.25,.5,.25],'upper')):
        atom = np.asarray(atoms)
        coefficients = [np.dot(weights,atom**power) for power in (1,2,3)]
        lo,hi = moments_interval(*coefficients)
        exact = sum(w/(1-a) for w,a in zip(weights,atoms,strict=True))
        assert lo-1e-13<=exact<=hi+1e-13
        if sharp in ('both','lower'):
            assert abs(lo-exact)<1e-13
        if sharp in ('both','upper'):
            assert abs(hi-exact)<1e-13
        two_lo,two_hi = two_moment_interval(*coefficients[:2])
        assert two_lo-1e-13<=exact<=two_hi+1e-13
    for nodes, endpoint in (([0,.22],0),([.22,.5],1)):
        first,second = (sum(x**n for x in nodes)/2 for n in (1,2))
        assert abs(two_moment_interval(first,second)[endpoint]-sum(.5/(1-x) for x in nodes))<1e-13


class Catalogue:
    def __init__(self, size):
        self.flow = Plenum(size)
        self.mask = MASK if size==32 else MASK.repeat(2,axis=1).repeat(2,axis=2)
        self.affected = [np.flatnonzero(mask.ravel()<1) for mask in self.mask]
        self.dofs = [self.flow.dofs[ids] for ids in self.affected]
        self.local = darcy.LOCAL

    def apply_update(self, member, potential, material):
        dofs = self.dofs[member]
        local_diff = np.append(potential,0)[dofs]@self.local
        delta = GAMMA*material.ravel()[self.affected[member]]
        return np.bincount(dofs.ravel(),weights=(delta[:,None]*local_diff).ravel(),
                           minlength=self.flow.size+1)[:-1]

    def prepare(self, material):
        p = self.flow
        data = np.bincount(p.index,weights=p.local*material.ravel()[p.element],
                           minlength=np.prod(p.shape)).reshape(p.shape)
        factor = cholesky_banded(data,lower=True,check_finite=False,overwrite_ab=True)
        u0 = cho_solve_banded((factor,True),p.flow,check_finite=False)
        values = np.append(u0,0)[p.dofs]
        energy = material.ravel()*np.einsum('ei,ij,ej->e',values,self.local,values)/u0[0]
        hit = np.array([energy[indices].sum() for indices in self.affected])
        return factor,u0,hit

    def method(self, material, cap, method):
        start = perf_counter_ns()
        exact = 0
        rhs = 0
        third_products = 0
        intervals = []
        if method=='direct':
            nominal = self.flow.pressure(material)
            members = np.arange(len(self.mask))
            initial = None
            status = 'accept'
        else:
            factor,u0,hit = self.prepare(material)
            nominal = u0[0]
            lo,hi = 1/(1-hit/2)-GUARD,1+hit+GUARD
            initial = lo,hi
            status = 'reject' if max(lo)>cap else 'accept'
            members = np.argsort(-hi,kind='stable') if status=='accept' else ()
        for j in members:
            if initial is not None and hi[j]<=cap:
                break
            if method not in ('direct','field'):
                residual = self.apply_update(j,u0,material)
                z = cho_solve_banded((factor,True),residual,check_finite=False)
                rhs += 1
                first,second = GAMMA*hit[j],residual@z/nominal
                interval = two_moment_interval(first,second) if method in ('twomoment','progressive') else None
                if interval is None or (method=='progressive' and interval[0]-GUARD<=cap<interval[1]+GUARD):
                    bz = self.apply_update(j,z,material)
                    third = z@bz/nominal
                    third_products += 1
                    if method!='cg':
                        interval = moments_interval(first,second,third)
                if method=='cg' and second-third>1e-15:
                    step = second/(second-third)
                    new = (1-step)*residual+step*bz
                    image = cho_solve_banded((factor,True),new,check_finite=False)
                    rhs += 1
                    tail = max(0,new@image/nominal)
                    center = 1+first+step*second
                    interval = center+tail,center+tail/(1-GAMMA)
                elif method=='cg':
                    interval = lo[j],hi[j]
                lower,upper = max(lo[j],interval[0]-GUARD),min(hi[j],interval[1]+GUARD)
                intervals.append((int(j),lower,upper))
                if lower>cap:
                    status = 'reject'
                    break
                if upper<=cap:
                    continue
            pressure = self.flow.pressure(material*self.mask[j])/nominal
            exact += 1
            if pressure>cap:
                status = 'reject'
                break
        return status,exact,rhs,perf_counter_ns()-start,initial,intervals,third_products


def refined(source,index):
    return index%6==0 if source=='Bolstern' else index<4


def reference(size, material, coarse, solver):
    if size==32:
        return coarse['head'],coarse['flow']
    independent = Independent(size)
    base = independent.pressure(material)
    other = solver.flow.pressure(material)
    a = [independent.pressure(material*m)/base for m in solver.mask]
    b = [solver.flow.pressure(material*m)/other for m in solver.mask]
    np.testing.assert_allclose(a,b,rtol=0,atol=GUARD)
    return a,b


def check(run, truth, cap):
    status,_,_,_,initial,intervals,_ = run
    a,b = map(np.asarray,truth)
    expected = 'reject' if max(a)>cap else 'accept'
    assert expected == ('reject' if max(b)>cap else 'accept') == status
    if initial is not None:
        lo,hi = initial
        assert np.all(lo<=np.minimum(a,b)) and np.all(hi>=np.maximum(a,b))
    for j,lo,hi in intervals:
        assert lo<=min(a[j],b[j])<=max(a[j],b[j])<=hi,(j,lo,hi,a[j],b[j])


def summarize(rows, methods):
    for n in (32,64):
        panel = [row for row in rows if int(row['size'])==n]
        for cap in (*CAPS[:3],None):
            selection = [r for r in panel if cap is None or float(r['cap'])==cap]
            print(n, 'all caps' if cap is None else cap)
            for method in methods:
                by_case = defaultdict(list)
                for row in selection:
                    if row['method']==method:
                        by_case[row['sha256'],row['cap']].append(row)
                seconds = sum(np.median([int(row['elapsed_ns']) for row in values])
                              for values in by_case.values())/1e9
                print(method,len(by_case),'seconds',round(seconds,6),'fallback',
                      sum(int(values[0]['exact_blockage_solves']) for values in by_case.values()),
                      'nominal-factor RHS',sum(int(values[0]['factor_rhs']) for values in by_case.values()),
                      'third products',sum(int(values[0]['third_products']) for values in by_case.values()))


def run(verify=False,ablation=False):
    diagonal_controls()
    methods = ABLATION if ablation else METHODS
    filename = HERE/'heldout-pressure-moment-ablation.csv' if ablation else OUTPUT
    coarse = {row['sha256']:row for row in read('heldout-pressure-truth.json.gz')}
    engines = {n:Catalogue(n) for n in (32,64)}
    prior = {}
    if verify:
        with filename.open() as stream:
            prior = {(int(r['size']),r['sha256'],float(r['cap']),r['method']):r
                     for r in csv.DictReader(stream) if r['repeat']=='0'}
    rows = []
    seen = defaultdict(int)
    start = process_time()
    for source,y,x,digest,base,_ in records():
        index = seen[source]
        seen[source] += 1
        for n in (32,64) if refined(source,index) else (32,):
            material = base if n==32 else base.repeat(2,axis=0).repeat(2,axis=1)
            engine = engines[n]
            truth = reference(n,material,coarse[digest],engine)
            for cap in CAPS[:3]:
                for repeat in range(1 if verify else 3):
                    offset = (repeat+index+CAPS.index(cap))%len(methods)
                    order = methods[offset:]+methods[:offset]
                    for method in order:
                        result = engine.method(material,cap,method)
                        check(result,truth,cap)
                        status,exact,rhs,elapsed,*_ = result
                        if verify:
                            row = prior.pop((n,digest,cap,method))
                            assert (status,exact,rhs)==(row['status'],int(row['exact_blockage_solves']),
                                                        int(row['factor_rhs']))
                        rows.append(dict(size=n,source=source,y=y,x=x,sha256=digest,cap=cap,repeat=repeat,
                                         method=method,status=status,nominal_solves=1,exact_blockage_solves=exact,
                                         factor_rhs=rhs,elapsed_ns=elapsed,third_products=result[-1]))
            assert process_time()-start<180, 'frozen local CPU budget reached'
    assert len(rows)==96*3*len(methods)*(1 if verify else 3) and not prior
    if not verify:
        with filename.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        summarize(rows,methods)
    print('Validated',len(rows),'timed decisions in',round(process_time()-start,2),'CPU seconds')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true',help='Recompute logical results without changing archived timings')
    parser.add_argument('--ablation',action='store_true',help='Run the separately frozen six-arm comparison')
    args = parser.parse_args()
    run(args.verify,args.ablation)
