"""Remove deployed policy knots on the frozen reservoir crossing."""
import argparse
from fractions import Fraction as F
from itertools import pairwise
from pathlib import Path
from time import process_time

import numpy as np

from absolute import shares, tail_costs
from affine_panel_check import parents
from affine_transfer import cases
from compromise import Program
from compromise_verify import UNIT
from fixed_geometry import nominal_field
from pressure_gap import HERE
from read_one import LIMIT, MENU, condition, transport
from read_one_precision import native
from read_one_study import write
from reply_unrounded import Independent, N, Plenum, cases as fields
from reveal import BETA, cover
from reveal_check import verify_rule


def run(path):
    budget = dict(start=process_time(), lp=0, max_lp=2000, cpu_cap=90)
    key = ('reservoir', 'Tarbert', '24', 41)
    row = next(r for *ident, r in cases() if tuple(ident) == key)
    loc = MENU[key[-1]]
    coarse, archive = parents()[key[:3]]
    refs = archive[str(key[-1])]['refs']
    knots = sorted(map(int, refs))
    policies, points, competitors = {}, {}, {}
    for s in knots:
        sub = condition(row, loc, s)
        ref = refs[str(s)]
        x = (ref or coarse)['joint']['x']
        policies[s] = x if ref else transport(x, loc, sub['mass'][loc[0]])
        points[s] = shares(sub, policies[s])
        solver = Program(sub)
        for k in (1, 2):
            ref, _ = solver.solve(np.array([k]), None, 32)
            competitors[s, k] = tail_costs([BETA*v for v in shares(sub,ref['x'])])[k-1]
            budget['lp'] += 1
    rules = []
    for interior in [[], *([s] for s in knots[1:-1]), knots[1:-1]]:
        use = [knots[0], *interior, knots[-1]]
        cells = []
        losing = None
        for left, right in pairwise(use):
            for s in knots:
                if not left <= s <= right:
                    continue
                t = F(s-left, right-left)
                hits = [(1-t)*u+t*v for u,v in zip(points[left],points[right],strict=True)]
                costs = tail_costs([BETA*v for v in hits])
                for k in (1, 2):
                    excess = int(UNIT*(costs[k-1]-competitors[s, k]))
                    if excess > LIMIT:
                        losing = [s,k,excess]
                        break
                if losing:
                    break
            if losing:
                break
            block = cover(row, loc, [policies[left], policies[right]], [1,2],
                          budget, LIMIT, 5, span=(left,right))
            if block is None:
                cells = []
                break
            cells.extend(block)
        if losing or not cells:
            rules.append(dict(knots=use, defeating=losing))
            continue
        upper = max(p['cap'] for c in cells for p in c['proofs'])
        rule = dict(knots=use, tails=[1,2], endpoints=[policies[s] for s in use],
                    cells=cells, upper=upper)
        rule['digital'] = verify_rule(row,loc,rule,None)[1]
        rules.append(rule)
    mat = next(a for p,source,i,a,*_ in fields() if (p,source,i)==key[:3])
    for label,engine in [('head',Independent(N)),('flow',Plenum())]:
        _,field = nominal_field(engine,mat)
        for rule in rules:
            if 'cells' in rule:
                rule[label] = verify_rule(row,loc,rule,native(field,None))[1]
    data = dict(location=key, rules=rules, lp=budget['lp'], seconds=process_time()-budget['start'])
    assert data['seconds'] < 90 and data['lp'] <= 2000
    write(path, data)
    print([(r['knots'],r.get('defeating') or [r.get('digital'),r.get('head')]) for r in rules],
          data['lp'], round(data['seconds'],2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'delivery-policy.json.gz')
    run(parser.parse_args().out)
