"""Check stronger static bounds and reuse already paid states on the Darcy catalogue."""
import csv
from hashlib import sha256
from time import perf_counter_ns, process_time_ns

import numpy as np

from aquifer_sources import windows
from fixed_geometry import MASK, Plenum, darcy, nominal_field
from hit_packet import hit_sums
from pressure_gap import HERE, read
from read_one import MENU, condition, observe, state
from read_one_pressure import regional_upper

GUARD = 1e-8
METHODS = ('material', 'static', 'anchors', 'pair')
CATALOGUE = len(MASK)


def public_bounds(material):
    """Return the row-flux uppers in pressure units, including the nominal upper."""
    inv = 1/material
    row = inv.mean(axis=1)
    resistance = np.broadcast_to(row[:, None], (len(row), CATALOGUE)).copy()
    resistance[:, :-1] += inv/len(row)
    resistance[:len(row)//2, 1:] += inv[:len(row)//2]/len(row)
    return 1/(1/resistance).mean(axis=0), 1/(1/row).mean()


def flux(engine, pressure, material):
    p = np.append(pressure, 0.)[engine.dofs]
    return (p-p[:, :1])*material.ravel()[:, None]


def moment(left, projected, inverse):
    """Apply the 33 tapered reciprocal material profiles to one cross moment."""
    cells = np.einsum('ei,ei->e', left, projected)*inverse.ravel()
    return cells.sum()+hit_sums(cells.reshape(inverse.shape))


def imbalance(engine, projected):
    residual = np.bincount(engine.dofs.ravel(), weights=projected.ravel(),
                           minlength=engine.size+1)[:-1]-engine.flow
    return np.max(np.abs(residual))


def solve(engine, material, method):
    start = perf_counter_ns()
    cpu_start = process_time_ns()
    reference = 0
    residual = 0.
    history = []
    if method == 'scan':
        purchases = list(range(CATALOGUE))
        values = [engine.pressure(material*mask) for mask in MASK]
        where = int(np.argmax(values))
        best = values[where]
    else:
        upper, scale = public_bounds(material)
        if method != 'material':
            reference = 1
            p0 = engine.potential(material)
            q0 = flux(engine, p0, material)
            q0_image = q0@darcy.LOCAL
            inv = 1/material
            base = moment(q0, q0_image, inv)
            upper = np.minimum(upper, base)
            scale = p0[0]
            residual = imbalance(engine, q0_image)
        active = np.ones(CATALOGUE, dtype=bool)
        purchases, values = [], []
        best, where = -np.inf, None
        while active.any():
            priority = np.where(active, upper, -np.inf)
            j = int(np.argmax(priority))
            history.append(priority)
            if priority[j]+GUARD*scale < best:
                break
            altered = material*MASK[j]
            pj = engine.potential(altered)
            value = pj[0]
            if value > best:
                best, where = value, j
            values.append(float(value))
            purchases.append(j)
            active[j] = False
            if method in ('anchors', 'pair') and active.any():
                qj = flux(engine, pj, altered)
                image = qj@darcy.LOCAL
                residual = max(residual, imbalance(engine, image))
                bound = moment(qj, image, inv)
                if method == 'pair':
                    delta = qj-q0
                    image_delta = delta@darcy.LOCAL
                    slope = moment(delta, q0_image, inv)
                    curvature = moment(delta, image_delta, inv)
                    reduction = np.divide(slope*slope, curvature,
                                          out=np.zeros_like(curvature), where=curvature > 1e-26*scale)
                    bound = np.minimum(bound, base-reduction)
                upper = np.minimum(upper, bound)
    wall = perf_counter_ns()-start
    cpu = process_time_ns()-cpu_start
    return dict(method=method, references=reference, purchases=purchases, pressures=values,
                maximum=float(best), winner=where, wall_ns=wall, cpu_ns=cpu,
                residual=float(residual), history=history)


def check(result, head, flow, nominal):
    truth = np.maximum(head, flow)
    guard = GUARD*nominal
    assert result['residual'] < 1e-8
    np.testing.assert_allclose(result['pressures'], flow[result['purchases']], rtol=0, atol=guard)
    assert abs(result['maximum']-max(truth)) <= guard
    assert abs(result['maximum']-truth[result['winner']]) <= guard
    slacks = [(bound-truth)[np.isfinite(bound)].min() for bound in result.pop('history')]
    if slacks:
        assert min(slacks) >= -guard
    result['min_upper_slack'] = min(slacks, default='')


def checked_count(upper, guard, truth):
    assert np.min(upper+guard-truth) >= 0
    return int(np.count_nonzero(upper+guard >= truth.max()))


def ceiling(material, saved, engine):
    """Evaluate the previous and stronger static information ceilings on both traces."""
    assembled = []
    static_upper, _ = public_bounds(material)
    for name in ('head', 'flow'):
        p, field = nominal_field(engine[name], material)
        row = state(field)
        assert all(row[k]==saved['row'][k] for k in ('mass','background'))
        true = np.asarray(saved['physical'][name])
        static = static_upper/p
        upper, guard = regional_upper(row)
        coarse = checked_count(np.minimum(upper,static), guard, true)
        full = checked_count(np.minimum(1+hit_sums(field),static), GUARD, true)
        counts = []
        for location in MENU:
            sub = condition(row, location, observe(field, row, location))
            upper, guard = regional_upper(sub)
            counts.append(checked_count(np.minimum(upper,static),guard,true))
        assembled.append((coarse, full, counts))
    assert assembled[0] == assembled[1]
    return assembled[0]


def write(name, rows):
    with (HERE/name).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    from pair_transfer import Independent, N
    start = process_time_ns()
    solver = Plenum()
    engines = {'head': Independent(N), 'flow': solver}
    timing, counts = [], []
    data = read('aquifer-results.json.gz')
    for i, (source,saved) in enumerate(zip(windows(),data,strict=True)):
        site, face, y, x, raw = source
        digest = sha256(raw.astype('<f8').tobytes()).hexdigest()
        assert (site,face,y,x,digest)==tuple(saved[k] for k in ('site','face','z','x','sha256'))
        identity = dict(site=site, face=face, y=y, x=x, sha256=digest)
        material = raw/np.sqrt(raw.min()*raw.max())
        trace = saved['physical']
        head, flow = [p*np.asarray(trace[name]) for p,name in zip(trace['nominal'],('head','flow'),strict=True)]
        coarse, full, reads = ceiling(material,saved,engines)
        counts.append(dict(**identity, coarse=coarse, full=full, oracle=min(reads),
                           oracle_idx=reads.index(min(reads)), **{f'read_{j}':n for j,n in enumerate(reads)}))
        for repeat in range(3):
            offset = (repeat+i)%len(METHODS)
            order = METHODS[offset:]+METHODS[:offset]
            if repeat == 0:
                order += ('scan',)
            for method in order:
                result = solve(solver,material,method)
                check(result,head,flow,trace['nominal'][0])
                result['solves'] = len(result['purchases'])+result['references']
                timing.append(dict(**identity, repeat=repeat, **result))
    assert len(counts) == 100 and len(timing)==1300
    flows = sum(r['solves'] for r in timing)+2*len(counts)
    cpu = (process_time_ns()-start)/1e9
    assert flows <= 30000 and cpu <= 180
    write('pressure-reanalysis-reads.csv',counts)
    write('pressure-reanalysis-timing.csv',timing)
    print('total single-thread CPU seconds',round(cpu,2),'flows',flows)
    for site in ('Herten','Descalvado'):
        rows = [r for r in counts if r['site']==site]
        print(site,{k:sum(r[k] for r in rows) for k in ('coarse','oracle','full')})
        for method in (*METHODS,'scan'):
            rows = [r for r in timing if r['site']==site and r['method']==method]
            print(method,'solves',sum(r['solves'] for r in rows)/len({r['repeat'] for r in rows}),
                  'wall seconds for panel',sum(r['wall_ns'] for r in rows)/1e9/len({r['repeat'] for r in rows}))


if __name__ == '__main__':
    main()
