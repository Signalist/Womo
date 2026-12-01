"""Reprice the frozen affine policies and objective-specific challengers without fitting."""
import argparse
import csv
from fractions import Fraction as F
import sys

from absolute import shares, tail_costs
from affine_recheck import check
from affine_reply import OUT as DISCOVERY
from compromise_verify import POINT, Q, UNIT, WEIGHT, weights
from continuum import ceil_units
from fixed_geometry import nominal_field
from local import M, support
from pressure_gap import read
from read_one import LIMIT, MENU, condition, state
from read_one_precision import native
from reply_unrounded import Independent, N, Plenum, cases, raw_state, real_shares
from reveal import BETA, OUTPUT, PANEL_OUTPUT, PRICE_OUTPUT


def verify_rule(row, loc, rule, raw):
    tails = rule['tails']
    cuts = rule.get('cuts', [])
    assert all(c['k'] in tails and F(c['beta']) == BETA for c in cuts)
    lower = max(0, check(row, loc, cuts, BETA, raw)) if cuts else 0
    if raw is None:
        assert lower == rule.get('lower', 0)
    if not rule.get('cells'):
        return lower, UNIT  # At half strength every normalized surcharge lies in [0,1].
    q = row['mass'][loc[0]]
    ends = {}
    knots = rule.get('knots', [0, q])
    assert knots == sorted(set(knots)) and knots[0] == 0 and knots[-1] == q
    for s, x in zip(knots, rule['endpoints'], strict=True):
        if raw is None:
            ends[s] = shares(condition(row, loc, s), x)
        else:
            sub, _, m, b = raw_state(row, loc, s, *raw)
            ends[s] = real_shares(sub, m, b, x)
    vertices = {}
    last = upper = 0
    for cell in rule['cells']:
        a, b = cell['a'], cell['b']
        assert last == a < b <= q
        left = max(v for v in knots if v <= a)
        right = min(v for v in knots if v >= b)
        assert not any(a < v < b for v in knots)
        last = b
        for s in (a, b):
            if s in vertices:
                continue
            t = F(s-left, right-left)
            hits = [(1-t)*u+t*v for u, v in zip(ends[left], ends[right], strict=True)]
            sub = condition(row, loc, s) if raw is None else raw_state(row, loc, s, *raw)[1]
            vertices[s] = sub, tail_costs([BETA*y for y in hits])
        for k, proof in zip(tails, cell['proofs'], strict=True):
            z = [F(n, k*WEIGHT) for n in weights(proof['w'], k)]
            anchors = [F(n, POINT) for n in proof['t']]
            assert len(anchors) == M and all(0 <= u < 1 for u in anchors)
            slopes = [w/(1-u)**2 for w, u in zip(z, anchors, strict=True)]
            intercept = -sum(w*(u/(1-u))**2 for w, u in zip(z, anchors, strict=True))
            for s in (a, b):
                sub, costs = vertices[s]
                linear = support(sub['mass'], sub['background'], slopes, sub['columns'])/Q
                cap = ceil_units(costs[k-1]-intercept-BETA*linear)
                if raw is None:
                    assert cap <= proof['cap'] <= rule['upper']
                upper = max(upper, cap)
    assert last == q and lower <= upper
    return lower, upper


def combine(bounds):
    # For the same decision class, any valid upper/lower from either fit remains valid.
    return max(b[0] for b in bounds), min(b[1] for b in bounds)


def export(panel_check):
    primary = read(OUTPUT.name)
    price = read(PRICE_OUTPUT.name)
    discovery = ('reservoir', 'Upper Ness', '39', 44)
    assert all((r['index'], r['idx'], F(r['beta'])) == ('39', 44, BETA) for r in (primary, price))
    records = {discovery: primary['results']+price['results']}
    if panel_check:
        for d in read(PANEL_OUTPUT.name):
            key = tuple(d[f] for f in ('panel', 'source', 'index', 'idx'))
            assert key not in records and [r['tails'] for r in d['results']] == [[1], [2], [1, 2]]
            records[key] = d['results']
        assert len(records) == 28
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['study','panel','source','record','location','priced','fixed','assembly',
                     'tail1_lo','tail1_hi','tail2_lo','tail2_hi','shared_lo','shared_hi',
                     'price_lo','price_hi','tolerance_separation','known_fails','shared_passes'])
    seen = set()
    engines = [('head', Independent(N)), ('flow', Plenum())]
    for panel, source, i, mat, row, _, _, priced, fixed in cases():
        keys = [key for key in records if key[:3] == (panel, source, i)]
        if not keys:
            continue
        fields = [('digital', None)]
        for name, engine in engines:
            _, field = nominal_field(engine, mat)
            assert all(state(field)[k] == row[k] for k in ('mass','background'))
            fields.append((name, native(field, None)))
        for key in keys:
            assert key not in seen
            seen.add(key)
            idx = key[-1]
            loc = MENU[idx]
            study = 'discovery' if key == discovery else 'transfer'
            for name, raw in fields:
                groups = {(1,): [], (2,): [], (1, 2): []}
                for rule in records[key]:
                    groups[tuple(rule['tails'])].append(verify_rule(row, loc, rule, raw))
                if key == discovery:
                    cuts = read(DISCOVERY.name)['cuts']
                    assert {c['k'] for c in cuts} == {1, 2}
                    archived = check(row, loc, cuts, BETA, raw)
                    if raw is None:
                        assert archived == primary['common_lower'] == price['common_lower']
                    groups[1, 2].append((archived, UNIT))
                first, second, shared = [combine(bounds) for bounds in groups.values()]
                known_lo, known_hi = map(max, zip(first, second, strict=True))
                lo, hi = max(0, shared[0]-known_hi), shared[1]-known_lo
                assert all(a<=b for a,b in (first, second, shared, (lo,hi)))
                writer.writerow([study, panel, source, i, idx, int(idx==priced), int(idx==fixed), name,
                                 *first, *second, *shared, lo, hi, int(known_hi<=LIMIT<shared[0]),
                                 int(known_lo>LIMIT), int(shared[1]<=LIMIT)])
    assert seen == set(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', action='store_true')
    export(parser.parse_args().panel)
