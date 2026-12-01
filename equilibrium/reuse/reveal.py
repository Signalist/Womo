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
PRICE_OUTPUT = HERE / 'reveal-price-39.json.gz'
PANEL_OUTPUT = HERE / 'reveal-panel.json.gz'


def cover(row, loc, endpoints, tails, budget, tolerance, depth_limit, *, span=None):
    """Verify one affine segment; subdivision leaves its endpoints unchanged."""
    left, right = span if span is not None else (0, row['mass'][loc[0]])
    assert left < right
    ends = [shares(condition(row, loc, s), x) for s, x in zip((left, right), endpoints, strict=True)]
    cache = {}

    def vertex(s):
        if s not in cache:
            t = F(s-left, right-left)
            hits = [(1-t)*u+t*v for u, v in zip(*ends, strict=True)]
            cache[s] = Vertex(row, loc, s, None, BETA, affine_hits=hits)
        return cache[s]

    cells = []
    pending = [(left, right, 0)]
    while pending:
        a, b, depth = pending.pop()
        solver = Simplex([vertex(a), vertex(b)])
        proofs = [solver.propose(k, budget, repair=True, tolerance=tolerance) for k in tails]
        if any(p is None for p in proofs):
            return None
        if max(p['cap'] for p in proofs) > tolerance and depth < depth_limit and b-a > 1:
            m = (a+b)//2
            pending.extend([(m, b, depth+1), (a, m, depth+1)])
        else:
            cells.append(dict(a=a, b=b, proofs=proofs))
    return cells


def fit(row, idx, tails, budget, *, price=False):
    loc = MENU[idx]
    divisions, steps = (64, 120) if price else (16, 60)
    reserved = (divisions+1)*len(tails)+steps
    deadline = budget['start']+budget['cpu_cap']
    if process_time() >= deadline:
        return dict(tails=tails, status='unresolved', reason='CPU cap')
    if budget['lp']+reserved > budget['max_lp']:
        return dict(tails=tails, status='unresolved', reason='LP cap')
    try:
        model = synthesize(row, loc, (BETA,), divisions, steps, tail_sizes=tails,
                           stop_at_exclusion=not price, deadline=deadline)
    except TimeoutError:
        budget['lp'] += (divisions+1)*len(tails)
        return dict(tails=tails, status='unresolved', reason='CPU cap during comparator fits, reserved LPs charged')
    budget['lp'] += model['reference_lps'] + model['master_lps']
    tolerance = model['lower']+10**7 if price else LIMIT
    cells = cover(row, loc, model['endpoints'], tails, budget, tolerance, 8 if price else 5)
    upper = max(p['cap'] for c in cells for p in c['proofs']) if cells else None
    lower = model['lower']
    status = 'pass' if upper is not None and upper <= LIMIT else 'unresolved'
    if lower > LIMIT:
        assert upper is None or lower <= upper
        status = 'fail'
    return dict(tails=tails, status=status, lower=lower, upper=upper,
                cuts=model['cuts'], endpoints=model['endpoints'], cells=cells,
                reference_lps=model['reference_lps'], master_lps=model['master_lps'])


def run(path, price=False):
    budget = dict(start=process_time(), lp=0, max_lp=3000 if price else 2000, cpu_cap=120)
    row = next(row for panel, _, i, idx, row in cases()
               if (panel, i, idx) == ('reservoir', '39', 44))
    cuts = read(DISCOVERY.name)['cuts']
    assert {c['k'] for c in cuts} == {1, 2}
    lower = check(row, MENU[44], cuts, BETA)
    assert lower > LIMIT
    menus = ([2], [1, 2]) if price else ([1], [2])
    results = [fit(row, 44, tails, budget, price=price) for tails in menus]
    elapsed = process_time()-budget['start']
    assert elapsed <= budget['cpu_cap'] and budget['lp'] <= budget['max_lp']
    write(path, dict(index='39', idx=44, beta=str(BETA), common_lower=lower,
                     results=results, lp=budget['lp'], cpu_seconds=elapsed))
    print('shared lower', lower, 'individual bounds',
          [(r['status'], r.get('lower'), r.get('upper')) for r in results],
          'LPs', budget['lp'], 'CPU', round(elapsed, 3))


def panel_study(path):
    start = process_time()
    results = []
    charged = 0
    for panel, source, index, idx, row in cases():
        if panel == 'development' or (panel, index, idx) == ('reservoir', '39', 44):
            continue
        now = process_time()
        budget = dict(start=now, cpu_cap=min(40, 600-(now-start)),
                      lp=0, max_lp=min(2000, 20000-charged))
        rules = [fit(row, idx, tails, budget, price=True) for tails in ([1], [2], [1, 2])]
        elapsed = process_time()-now
        charged += budget['lp']
        results.append(dict(panel=panel, source=source, index=index, idx=idx,
                            results=rules, lp=budget['lp'], cpu_seconds=elapsed))
        write(path, results)
        print(panel, index, idx, [r['status'] for r in rules],
              'LPs', budget['lp'], 'CPU', round(elapsed, 2), flush=True)
    assert len(results) == 27 and charged <= 20000
    print('total LPs', charged, 'CPU', round(process_time()-start, 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--price', action='store_true')
    modes.add_argument('--panel', action='store_true')
    args = parser.parse_args()
    if args.panel:
        panel_study(args.out or PANEL_OUTPUT)
    else:
        run(args.out or (PRICE_OUTPUT if args.price else OUTPUT), args.price)
