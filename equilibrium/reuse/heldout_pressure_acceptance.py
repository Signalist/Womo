"""Replay fixed-cap qualification on 80 preselected mapped conductivity windows."""
import csv
from collections import defaultdict
from functools import lru_cache
from time import process_time

import numpy as np
from scipy.optimize import linprog

from compromise import partition
from compromise_verify import WEIGHT
from fixed_geometry import MASK, nominal_field
from local import COLS, M, Q, support
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, read
from read_one import MENU, condition, observe, state
from read_one_pressure import regional_upper
from read_one_study import write as save_trace
from regional_bolstern import tiles as bolstern_tiles
from regional_made import tiles as made_tiles
from spe10 import pressure

CAPS = (1.04681, 1.05370, 1.06305, 1.50)
READS = (59, 61)
GUARD = 1e-8
ARMS = ('coarse', 'read29', 'read31', 'full', 'oracle')
MODES = ('record', 'with_public_material')


@lru_cache(maxsize=65)
def incidence(columns):
    choices = np.array([k for group in columns for k in group])
    rows = np.arange(M)[:, None]
    hits = ((rows == choices) | (rows == choices+1)).astype(int)
    groups = np.repeat(np.arange(len(columns)), [len(g) for g in columns])
    return hits, np.eye(len(columns))[groups].T


def bounds(record):
    columns = tuple(record.get('columns', COLS))
    hits, groups = incidence(columns)
    background = np.asarray(record['background'])/Q
    masses = np.asarray(record['mass'])/Q
    upper, guard = regional_upper(record)
    starts = np.cumsum([0]+[len(group) for group in columns[:-1]])
    minimum = background+np.minimum.reduceat(hits,starts,axis=1)@masses
    lp = linprog(np.r_[np.zeros(hits.shape[1]),1], A_ub=np.column_stack((hits,-np.ones(M))),
                 b_ub=-background, A_eq=np.column_stack((groups,np.zeros(len(columns)))),
                 b_eq=masses, bounds=(0,None), method='highs')
    assert lp.success, lp.message
    weights = partition(-lp.ineqlin.marginals,WEIGHT)
    assert sum(weights)==WEIGHT and min(weights)>=0
    dual = support(record['mass'],record['background'],weights,columns)/(Q*WEIGHT)
    assert max(minimum) <= dual+1e-7 and dual <= lp.fun+1e-7
    lower = 1/(1-np.maximum(0,minimum-guard)/2)-GUARD
    peak_lower = max(max(lower),1/(1-max(0,dual-guard)/2)-GUARD)
    return peak_lower,upper+guard


def certify(lower, upper, truth, cap):
    if lower > cap:
        status, cost = 'reject', 0
    else:
        candidates = np.argsort(-upper,kind='stable')
        cost = 0
        status = 'accept'
        for index in candidates:
            if upper[index] <= cap:
                break
            cost += 1
            if truth[index] > cap:
                status = 'reject'
                break
    assert (status=='accept') == (max(truth)<=cap)
    return status,cost


def records():
    def label(affine, necessary):
        return 'affine' if affine else 'nonlinear' if necessary else 'unresolved'

    with (HERE/'regional-bolstern.csv').open() as stream:
        known = {(r['sha256'],int(r['read'])):label(r['affine_test']=='pass',bool(r['necessary']))
                 for r in csv.DictReader(stream)}
    for _,y,x,digest,material in bolstern_tiles():
        yield 'Bolstern',y,x,digest,material,tuple(known[digest,r] for r in READS)
    archived = {r['sha256']:r['reads'] for r in read('regional-made.json.gz')['rows']}
    for model,y,x,digest,material in made_tiles():
        old = archived[digest]
        assert tuple(r['read'] for r in old)==READS
        yield model,y,x,digest,material,tuple(label(r['common']['status']=='pass',r['common']['status']=='fail')
                                               for r in old)


def evaluate(material, engines):
    head,flow = engines
    nominal,field = nominal_field(head,material)
    flow_nominal,flow_field = nominal_field(flow,material)
    np.testing.assert_allclose(nominal,flow_nominal,rtol=1e-8,atol=0)
    np.testing.assert_allclose(field,flow_field,rtol=1e-6,atol=1e-10)
    changed = material*MASK
    head_values = np.array([pressure(head,m)/nominal for m in changed])
    flow_values = np.array([flow.pressure(m)/flow_nominal for m in changed])
    np.testing.assert_allclose(head_values,flow_values,rtol=0,atol=GUARD)
    hits = np.sum((MASK<1)*field,axis=(1,2))
    row = state(field)
    reads = [bounds(condition(row, loc, observe(field,row,loc))) for loc in MENU]
    coarse = bounds(row)
    full = (max(1/(1-hits/2))-GUARD, 1+hits+GUARD)
    material_lower = (1/changed.mean(axis=1)).mean(axis=1)/nominal-GUARD
    material_upper = 1/(1/(1/changed).mean(axis=2)).mean(axis=1)/nominal+GUARD
    public = max(material_lower),material_upper
    for lo,hi in [*reads,coarse,full,public]:
        assert lo <= min(head_values.max(),flow_values.max())+1e-10
        assert np.all(hi+1e-10>=np.maximum(head_values,flow_values))
    return head_values,flow_values,coarse,reads,full,public


def run():
    start = process_time()
    calibration = read('aquifer-results.json.gz')
    assert tuple(round(float(q),5) for q in np.quantile([max(r['physical']['flow']) for r in calibration],
                                                         [.25,.5,.75]))==CAPS[:3]
    assert tuple(MENU[i][1] for i in READS)==(29,31)
    engines = Independent(N),Plenum()
    rows, traces = [], []
    for source,y,x,digest,material,labels in records():
        truth,check,coarse,reads,full,public = evaluate(material,engines)
        identity = dict(source=source,y=y,x=x,sha256=digest,affine29=labels[0],affine31=labels[1])
        traces.append(dict(**identity,head=truth.tolist(),flow=check.tolist()))
        preference = {('affine','nonlinear'):'read29',('nonlinear','affine'):'read31'}.get(labels,'')
        for mode in MODES:
            def arm(bounds_pair):
                lo,hi = bounds_pair
                return (max(lo,public[0]),np.minimum(hi,public[1])) if mode==MODES[1] else bounds_pair
            controls = [arm(x) for x in (coarse,reads[READS[0]],reads[READS[1]],full)]
            prepared = [arm(x) for x in reads]
            for cap in CAPS:
                passes = max(truth)<=cap
                assert passes == (max(check)<=cap)
                costs = [certify(lo,hi,truth,cap)[1] for lo,hi in controls]
                costs.append(min(certify(lo,hi,truth,cap)[1] for lo,hi in prepared))
                scan = next((i+1 for i,p in enumerate(truth) if p>cap),M)
                rows.append(dict(**identity,cap=cap,mode=mode,truth_pass=int(passes),preference=preference,
                                 direct_scan_solves=scan+1, **{f'{name}_checks':cost for name,cost in zip(ARMS,costs,strict=True)}))
        assert process_time()-start < 240, 'frozen local CPU budget reached'
    assert len(traces)==80 and len(rows)==640
    assert len(traces)*2*(M+1)<=6000 and len(traces)*(len(MENU)+1)<=6000
    with (HERE/'heldout-pressure-acceptance.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save_trace(HERE/'heldout-pressure-truth.json.gz',traces)
    summary = defaultdict(list)
    for row in rows:
        summary[row['source'],row['mode'],row['cap']].append(row)
    for key,data in summary.items():
        print(*key,'pass',sum(r['truth_pass'] for r in data),'unresolved',
              [sum(r[f'{arm}_checks']>0 for r in data) for arm in ARMS],
              'blockage solves',[sum(r[f'{arm}_checks'] for r in data) for arm in ARMS])
    print('Serial CPU seconds',round(process_time()-start,2))


if __name__ == '__main__':
    run()
