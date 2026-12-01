"""Summarize the frozen Darcy loopback panel, optionally checking an independent run."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / 'interface-timings.json.gz'


def load(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def scientific_records(archive):
    # Client and server CPU and wall clocks vary across executions.
    records = {}
    for group in ('cold', 'hot', 'accuracy'):
        rows = {}
        for row in archive[group]:
            key = (row['window'], row.get('arm'), row.get('rep'))
            assert key not in rows
            rows[key] = {k: v for k, v in row.items() if not k.endswith('_ns')}
        records[group] = rows
    for group in ('window_count', 'solves', 'ranks', 'coarse_LPs'):
        records[group] = archive[group]
    return records


def summarize(archive):
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['method', 'members', 'nominals', 'bytes', 'round_trips',
                     'panel_seconds_median', 'panel_seconds_min', 'panel_seconds_max'])
    assert archive['window_count'] == 100
    cases = set(range(100))
    for arm in sorted({r['arm'] for r in archive['cold']}):
        rows = [r for r in archive['cold'] if r['arm'] == arm]
        totals = []
        times = []
        assert len(rows) == 3 * len(cases)
        for rep in range(3):
            batch = [r for r in rows if r['rep'] == rep]
            assert {r['window'] for r in batch} == cases
            sums = [sum(r.get(k, 0) for r in batch)
                    for k in ('members', 'nominals', 'tx', 'rx', 'trips')]
            totals.append((sums[0], sums[1], sums[2] + sums[3], sums[4]))
            times.append(sum(r['elapsed_ns'] for r in batch) / 1e9)
        assert len(set(totals)) == 1
        writer.writerow([arm, *totals[0], *(f'{v:.6f}' for v in (median(times), min(times), max(times)))])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', nargs='?', type=Path, default=ARCHIVE)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    current = load(args.archive)
    if args.check_against:
        assert scientific_records(current) == scientific_records(load(args.check_against))
    summarize(current)
