"""Compare revealing two pressure objectives with sharing an affine reply rule."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from time import process_time

from absolute import shares
from affine_recheck import check
from affine_reply import OUT as DISCOVERY, synthesize
from affine_transfer import cases
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write
from simplex_cover import Simplex, Vertex

BETA = F(1, 2)
OUTPUT = HERE / 'reveal-39.json.gz'


def cover(row, loc, endpoints, tails, budget):
    """One global rule; splitting intervals refines only its verification."""
    q = row['mass'][loc[0]]
    ends = [shares(condition(row, loc, s), x) for s, x in zip((0, q), endpoints, strict=True)]
    cache = {}

    def vertex(s):
        if s not in cache:
            t = F(s, q)
            hits = [(1-t)*u+t*v for u, v in zip(*ends, strict=True)]
            cache[s] = Vertex(row, loc, s, None, BETA, affine_hits=hits)
        return cache[s]

    cells = []
    pending = [(0, q, 0)]
    while pending:
        a, b, depth = pending.pop()
        solver = Simplex([vertex(a), vertex(b)])
        proofs = [solver.propose(k, budget, repair=True) for k in tails]
        if any(p is None for p in proofs):
            return None
        if max(p['cap'] for p in proofs) > LIMIT and depth < 5 and b-a > 1:
            m = (a+b)//2
            pending.extend([(m, b, depth+1), (a, m, depth+1)])
        else:
            cells.append(dict(a=a, b=b, proofs=proofs))
    return cells


def fit(row, idx, tails, budget):
    loc = MENU[idx]
    divisions, steps = 16, 60
    if budget['lp']+(divisions+1)*len(tails)+steps > budget['max_lp']:
        return dict(tails=tails, status='unresolved', reason='LP cap')
    model = synthesize(row, loc, (BETA,), divisions, steps, tail_sizes=tails)
    budget['lp'] += model['reference_lps'] + model['master_lps']
    cells = cover(row, loc, model['endpoints'], tails, budget)
    upper = max(p['cap'] for c in cells for p in c['proofs']) if cells else None
    lower = model['lower']
    status = 'pass' if upper is not None and upper <= LIMIT else 'unresolved'
    if lower > LIMIT:
        assert upper is None or lower <= upper
        status = 'fail'
    return dict(tails=tails, status=status, lower=lower, upper=upper,
                cuts=model['cuts'], endpoints=model['endpoints'], cells=cells,
                reference_lps=model['reference_lps'], master_lps=model['master_lps'])


def run(path):
    budget = dict(start=process_time(), lp=0, max_lp=2000, cpu_cap=120)
    row = next(row for panel, _, i, idx, row in cases()
               if (panel, i, idx) == ('reservoir', '39', 44))
    cuts = read(DISCOVERY.name)['cuts']
    assert {c['k'] for c in cuts} == {1, 2}
    lower = check(row, MENU[44], cuts, BETA)
    assert lower > LIMIT
    results = [fit(row, 44, [k], budget) for k in (1, 2)]
    elapsed = process_time()-budget['start']
    assert elapsed <= 120 and budget['lp'] <= 2000
    write(path, dict(index='39', idx=44, beta=str(BETA), common_lower=lower,
                     results=results, lp=budget['lp'], cpu_seconds=elapsed))
    print('shared lower', lower, 'individual bounds',
          [(r['status'], r.get('lower'), r.get('upper')) for r in results],
          'LPs', budget['lp'], 'CPU', round(elapsed, 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    run(parser.parse_args().out)
