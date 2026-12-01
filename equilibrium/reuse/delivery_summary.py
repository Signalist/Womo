"""Print the fixed-ceiling decision margins and independently qualified search paths."""
import csv
import sys
from collections import Counter
from fractions import Fraction

from pressure_gap import UNIT, read

PASCALS = 100.0
METHODS = ('direct', 'common', 'separate', 'scalar', 'full')


def candidate_margins(records):
    count = crossings = 0
    width, distance = 0., float('inf')
    for record in records:
        for design in record['designs']:
            for j, member in enumerate(design['common_member']):
                # The individual feasible cost upper-bounds the optimum at this reply.
                lower = design['target_lower']
                allowance = design['p'] * design['errors']['separate'][j] / UNIT
                lo = PASCALS * max(member, lower['common'][j])
                hi = PASCALS * max(member, lower['scalar'][j] + allowance)
                assert lo <= hi + 1e-10
                count += 1
                crossings += lo <= PASCALS <= hi
                width = max(width, hi - lo)
                distance = min(distance, max(0., lo - PASCALS, PASCALS - hi))
    print(f'candidate-targets={count} crossing={crossings} '
          f'max_width_Pa={width:.12g} min_distance_Pa={distance:.12g}')


def main():
    audit = read('delivery-pump.json.gz')
    validated = read('delivery-validation.json.gz')
    keys = [(r['core'], r['index']) for r in audit['rows']]
    assert keys == [(core, i) for core in ('berea', 'bei') for i in range(16)]
    assert keys == [(r['core'], r['index']) for r in validated['rows']]
    for row in validated['rows']:
        for k in (1, 2):
            paths = [p for p in row['paths'] if p['k'] == k]
            assert {p['method'] for p in paths} == set(METHODS) and len(paths) == len(METHODS)
            assert len({p['returned'] for p in paths}) == 1
    candidate_margins(audit['rows'])
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('core', 'tail', 'method', 'problems', 'returned', 'unresolved_before_return',
                     'nominal_solves', 'blockage_solves', 'validation_solves', 'wall_s'))
    for core in ('berea', 'bei'):
        for k in (1, 2):
            for method in METHODS:
                paths = [p for row in validated['rows'] if row['core']==core
                         for p in row['paths'] if p['k']==k and p['method']==method]
                assert len(paths)==16
                steps = [s for p in paths for s in p['path']]
                writer.writerow((core, k, method, len(paths), sum(p['returned'] is not None for p in paths),
                                 sum(bool(p['unresolved_before_return']) for p in paths),
                                 sum(s['nominal'] for s in steps), sum(len(s['bought']) for s in steps),
                                 sum(s['validation_calls'] for s in steps),
                                 f"{sum(p['seconds'] for p in paths):.6f}"))
    counts = Counter()
    for row in validated['rows']:
        for d in row['designs']:
            for t in d['history'][-1]['targets']:
                counts[t['yes']] += 1
                if t['yes'] is None:
                    lo, hi = [PASCALS * float(Fraction(*t[key])) for key in ('lower','upper')]
                    print(f"unresolved {row['core']} {row['index']} tile={d['tile']} "
                          f"tail={t['k']} [{lo:.10f}, {hi:.10f}] Pa")
    print(f"qualified={counts[True]} excluded={counts[False]} unresolved={counts[None]}")


if __name__ == '__main__':
    main()
