"""Compare two different pressure differences on the archived half-strength panel."""
import csv
import gzip
import json
import sys
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
UNIT = 10**12
TAILS = (1, 8, 33)


def read(name):
    path = HERE / name
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        return json.load(stream)


def panels():
    sections = read('taper.json')['rows']
    optima = read('compromise.json.gz')['rows']
    certificates = read('continuum-ct.json')
    assert len(sections) == 144
    for row, opt, cert in zip(sections, optima, certificates, strict=True):
        keys = {(rec['rock'], rec['i']) for rec in (row, opt, cert)}
        assert len(keys) == 1
        # taper.py cross-checked both assemblies to 1e-10 in absolute pressure ratio.
        yield row['rock'], row['i'], row, opt, cert, row['truth'], 1e-10
    layers = read('spe10.json.gz')['rows']
    assert [row['layer'] for row in layers] == list(range(1, 86))
    for row in layers:
        truth = row['truth']['1/2']
        assembly = max(truth) * row['solver_difference']
        yield row['rock'], row['layer'], row, row['optimum'], row['certificate'], truth, assembly


def compare(row, opt, cert, truth, assembly):
    # Each tail ranks its own entries. The feasible witness is an upper bound on
    # the regional minimum; it is not a lower bound for a specific fixed geometry.
    hit = list(map(Fraction, cert['load']))
    assert 33 == len(hit) == len(truth) and hit == sorted(hit, reverse=True)
    witness = accumulate(1 / (1 - h / 2) for h in hit)
    pressure = accumulate(sorted(truth, reverse=True))
    cap = Fraction(cert['caps']['1/2']['profile'], UNIT)
    eps = row['rounding_l1']
    result = []
    for k, (total, measured, (lo, hi)) in enumerate(zip(witness, pressure, opt['tail_bounds'],
                                                          strict=True), 1):
        lo, hi = 1 + Fraction(lo, UNIT), 1 + Fraction(hi, UNIT)
        chosen = total / k
        assert lo <= hi and lo <= chosen
        excess_lo = max(0, chosen - hi)
        excess_hi = min(cap, chosen - lo)
        assert excess_lo <= excess_hi
        # At beta=1/2 the reciprocal response is 2-Lipschitz on [0,1].
        # Transport the same within-region proportions to the unrounded masses.
        # One risk moves by <=2 eps; an excess of two risks moves by <=4 eps.
        pressure_lo = measured / k - float(hi) - 2 * eps - assembly
        pressure_hi = measured / k - float(lo) + 2 * eps + assembly
        assert pressure_hi >= -1e-12
        separated = pressure_lo > float(excess_hi) + 4 * eps + 1e-12
        result.append((pressure_lo, pressure_hi, float(excess_lo), float(excess_hi), separated))
    return result


def main():
    records = {}
    for source, index, row, opt, cert, truth, assembly in panels():
        key = (source, index)
        assert key not in records
        records[key] = compare(row, opt, cert, truth, assembly)
    assert len(records) == 229
    groups = {'Sandstone CT': [v for (s, _), v in records.items() if s.startswith('S')],
              'SPE10': [v for (s, _), v in records.items() if s in ('Tarbert', 'Upper Ness')]}
    for (source, _), record in records.items():
        groups.setdefault(source, []).append(record)
    assert len(groups['Sandstone CT']) == 144 and len(groups['SPE10']) == 85
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['source', 'sections', 'tail', 'pressure_gap_med_low_pct', 'pressure_gap_med_high_pct',
                  'witness_excess_med_low_pct', 'witness_excess_med_high_pct', 'separated',
                  'separated_at_all_33'])
    for source, records_for_source in groups.items():
        all_separated = sum(all(values[-1] for values in record) for record in records_for_source)
        for k in TAILS:
            values = [record[k - 1] for record in records_for_source]
            columns = zip(*values, strict=True)
            medians = [f'{100 * median(column):.8f}' for column in list(columns)[:4]]
            out.writerow([source, len(values), k, *medians, sum(v[-1] for v in values), all_separated])


if __name__ == '__main__':
    main()
