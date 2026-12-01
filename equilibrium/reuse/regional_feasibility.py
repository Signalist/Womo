"""Close the all-reply feasibility question on the registered Herten cases."""
import csv
from fractions import Fraction
from math import ceil, floor
from time import process_time

from compromise_verify import UNIT
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_fit import Space, fit, references
from regional_holdout import tiles
from regional_price import Price
from regional_refine import balance
from regional_rocks import fields
from regional_study import confirmed
from regional_two import archive_rule


def investigate(row, raw, read, budget):
    loc = MENU[read]
    q = row['mass'][loc[0]]
    cols = condition(row, loc, 0)['columns']
    positions = sorted({j*q//16 for j in range(17)})
    refs = references(row, loc, positions, budget)
    result = dict(status='unresolved', attempts=[])
    for restrict in (True, False):
        budget['max_lp'] = 300 if restrict else 600
        pools = {loc[0]: cols[loc[0]]} if restrict else {
            j: block for j, block in enumerate(cols) if len(block)>1 and row['mass'][j]}
        try:
            for _ in range(4):
                knots = sorted(refs)
                model = Space(row, loc, knots, 'affine' if restrict else 'fixed', pools)
                weights, score, cuts = fit(model, refs, budget, unrestricted_knots=not restrict)
                entry = dict(restricted=restrict, samples=knots, fit=score)
                result['attempts'].append(entry)
                if cuts:
                    bounds = {name: Price(row, loc, cuts, field).score('fixed', pools)
                              for name, field in raw.items()}
                    entry['lower'] = bounds
                    if min(bounds.values()) > LIMIT:
                        result.update(status='unrestricted failure', cuts=cuts, lower=bounds)
                        return result
                if restrict and score > LIMIT/UNIT+1e-8:
                    break
                ends = model.allocations(weights)
                nodes, ends = balance(row, loc, [ends[0], ends[-1]]) if restrict else (knots, ends)
                proof = confirmed(row, loc, nodes, ends, budget, raw, depth=3)
                if not proof:
                    break
                entry['upper'] = proof['checked']
                if max(proof['checked'].values()) <= LIMIT:
                    result.update(status='region alone' if restrict else 'joint policy',
                                  rule=archive_rule(nodes, ends, proof))
                    return result
                cells = sorted(proof['cells'], key=lambda c:-max(p['cap'] for p in c['proofs']))[:4]
                extra = sorted({i for c in cells for x in (c['a'], Fraction(c['a']+c['b'],2), c['b'])
                                for i in (floor(x),ceil(x))} - refs.keys())
                if not extra or budget['lp']+2*len(extra)+1 > budget['max_lp']:
                    break
                refs.update(references(row, loc, extra, budget))
        except TimeoutError:
            result.setdefault('limits', []).append('restricted' if restrict else 'fallback')
    return result


def main():
    start = process_time()
    with (HERE/'regional-feasibility-cohort.csv').open() as stream:
        cases = list(csv.DictReader(stream))
    engines = {'head':Independent(N), 'flow':Plenum()}
    results = []
    solves = 0
    for face, tile, rank, y, x, digest, material in tiles():
        selected = [c for c in cases if c['face']==face and int(c['tile'])==tile]
        if not selected:
            continue
        row, raw = fields(engines, material)
        solves += 2
        for case in selected:
            assert digest == case['sha256'] and int(case['group'])==21
            budget = dict(start=start, cpu_cap=900, lp=0, max_lp=300)
            begin = process_time()
            result = investigate(row, raw, int(case['read']), budget)
            result.update(case=case, lp=budget['lp'], cpu=process_time()-begin)
            results.append(result)
            print(len(results),face,tile,case['read'],result['status'],budget['lp'],round(result['cpu'],2),flush=True)
            assert budget['lp']<=600
    assert [r['case'] for r in results]==cases and solves==98
    elapsed = process_time()-start
    assert elapsed<=900
    write(HERE/'regional-feasibility.json.gz',dict(rows=results,solves=solves,cpu=elapsed))


if __name__=='__main__':
    main()
