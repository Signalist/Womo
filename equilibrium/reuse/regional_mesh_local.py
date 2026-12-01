"""Close the two Descalvado single-region sufficiency tests at the frozen tolerance."""
from math import ceil, floor
from time import perf_counter, process_time

from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_fit import Space, fit, references
from regional_holdout import Transfer, sources
from regional_mesh import materials, refined
from regional_price import Price
from regional_refine import balance
from regional_study import confirmed
from regional_two import archive_rule


def try_policy(row, loc, raw, nodes, ends, budget, attempts, method):
    proof = confirmed(row, loc, nodes, ends, budget, raw, depth=4)
    cap = max(proof['checked'].values()) if proof else None
    attempts.append(dict(method=method, upper=cap, lp=budget['lp']))
    if cap is not None and cap <= LIMIT:
        return archive_rule(nodes, ends, proof), set()
    worst = sorted((proof or {}).get('cells', []),
                   key=lambda c: -max(p['cap'] for p in c['proofs']))[:4]
    extra = {v for c in worst for s in (c['a'], (c['a']+c['b'])/2, c['b'])
             for v in (ceil(s), floor(s))}
    return None, extra


def resolve(row, raw, src, original, budget, result):
    loc = MENU[61]
    pool = {loc[0]: condition(row, loc, 0)['columns'][loc[0]]}
    rule = Transfer(src, row, loc).rule(original)
    knots, ends = rule['knots'], rule['endpoints']
    q = row['mass'][loc[0]]
    pts = {j*q//16 for j in range(17)}
    for method in ('transferred', 'rebalanced'):
        if method == 'rebalanced':
            knots, ends = balance(row, loc, [ends[0], ends[-1]])
        found, extra = try_policy(row, loc, raw, knots, ends, budget, result['attempts'], method)
        if found:
            result.update(status='single region sufficient', rule=found)
            return
        pts.update(extra)
    refs = {}
    for grid in (16, 32, 64, 64, 64):
        pts.update(j*q//grid for j in range(grid+1))
        if not pts-refs.keys():
            break
        refs.update(references(row, loc, sorted(pts-refs.keys()), budget))
        model = Space(row, loc, sorted(refs), 'affine', pool)
        weights, _, cuts = fit(model, refs, budget, unrestricted_knots=True)
        if cuts:
            bounds = {name: Price(row, loc, cuts, v).score('affine', pool)
                      for name, v in raw.items()}
            if min(bounds.values()) > LIMIT:
                result.update(status='single region excluded', lower=bounds, cuts=cuts)
                return
        allocations = model.allocations(weights)
        nodes, ends = balance(row, loc, [allocations[0], allocations[-1]])
        found, pts = try_policy(row, loc, raw, nodes, ends, budget, result['attempts'], 'refitted')
        if found:
            result.update(status='single region sufficient', rule=found)
            return


def main():
    previous = read('regional-mesh.json.gz')
    src_key, src, group, _, original = sources()[1]
    assert src_key[-1] == 61 and group == 21
    site, material = next(materials())
    assert site == 'Descalvado'
    start, wall = process_time(), perf_counter()
    results = []
    for factor in (2, 4):
        grid = 32*factor
        old = next(r for r in previous['rows'] if (r['site'], r['grid'], r['read']) == (site, grid, 61))
        row, raw, _ = refined(material, factor)
        budget = dict(start=start, cpu_cap=900-previous['cpu'], lp=0, max_lp=4000-old['lp'])
        result = dict(grid=grid, status='unresolved', attempts=[])
        try:
            resolve(row, raw, src, original, budget, result)
        except TimeoutError:
            result['stop'] = 'budget'
        result['lp'] = budget['lp']
        results.append(result)
        assert result['lp'] <= budget['max_lp']
        print(grid, result['status'], result['attempts'], flush=True)
    cpu = process_time()-start
    assert cpu+previous['cpu'] <= 900
    assert sum(r['lp'] for r in previous['rows']+results) <= 30000
    write(HERE/'regional-mesh-local.json.gz', dict(rows=results, cpu=cpu, wall=perf_counter()-wall))


if __name__ == '__main__':
    main()
