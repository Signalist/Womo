"""Recover the nominal Darcy energies and price three certified worst-member queries."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from time import perf_counter, process_time

import numpy as np

from pressure_gap import HERE, TAILS, UNIT, panels
from spe10 import pressure, reservoir
from taper import Independent, MASKS, N, Plenum, Q, darcy, integer_vector, release, specimen

PATH = HERE / 'fixed-geometry.json.gz'
METHODS = ('material', 'energy', 'both')
MASK = np.asarray(MASKS)


def materials():
    sources = json.loads((HERE.parent / 'multirock/images.json').read_text())
    for source in sources:
        name = source['id']
        path = HERE.parents[1] / '.cache/multirock' / (name + '.raw')
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == source['raw_sha256']
        raw = np.memmap(path, mode='r', dtype='u1', shape=tuple(source['shape_zyx']))
        for i in range(16):
            material, where = specimen(source, raw, i)
            yield name, i, where['hash'], material
    raw = reservoir()
    for i, layer in enumerate(raw[0, :, 94:126, 22:38]):
        assert (layer > 0).all() and np.array_equal(layer, raw[1, i, 94:126, 22:38])
        digest = hashlib.sha256(layer.astype('<f8').tobytes()).hexdigest()
        yield ('Tarbert' if i < 35 else 'Upper Ness'), i + 1, digest, np.repeat(
            layer, 2, axis=1) / np.sqrt(layer.min() * layer.max())


def nominal_field(engine, material):
    if isinstance(engine, Independent):
        return pressure(engine, material, field=True)
    p = engine.potential(material)
    values = np.append(p, 0.)[engine.dofs]
    values -= values[:, :1].copy()
    cell = np.einsum('ij,jk,ik->i', values, darcy.LOCAL, values)
    return p[0], material * cell.reshape(material.shape) / p[0]


def top_means(values):
    return np.cumsum(np.sort(values)[::-1]) / np.arange(1, len(values) + 1)


def buy(upper, truth, guard, priority):
    order = np.argsort(-priority, kind='stable')
    best = -np.inf
    bought = []
    for j in order:
        if upper[j] + guard < best:
            break
        bought.append(int(j))
        best = max(best, truth[j])
    assert best == max(truth) and int(np.argmax(truth)) in bought
    return bought


def recover(source, truth, assembly, material, engine):
    nominal, field = nominal_field(engine, material)
    expected = source['nominal_scaled'] if 'layer' in source else source['scale']
    np.testing.assert_allclose(nominal, expected, rtol=1e-8, atol=0)
    np.testing.assert_allclose(field.sum(), 1, rtol=1e-8, atol=0)
    assert field.min() >= 0
    regional_mass = release(field)
    assert abs(sum(regional_mass) - 1) < 1e-8
    np.testing.assert_array_equal(integer_vector(regional_mass, Q),
                                  source['mass'] + source['background'])
    hit = np.sum((MASK < 1) * field, axis=(1, 2))
    energy_low = 1 / (1 - hit / 2)
    energy_high = 1 + hit
    changed = material * MASK
    # The trial head varies only across columns. Horizontal flux is constant along each row.
    material_low = (1 / changed.mean(axis=1)).mean(axis=1) / nominal
    row_resistance = (1 / changed).mean(axis=2)
    pressure_upper = 1 / (1 / row_resistance).mean(axis=1)
    material_high = pressure_upper / nominal
    guard = 1e-8
    assert assembly <= guard
    assert np.all(np.maximum(energy_low, material_low) <= truth + guard)
    assert np.all(np.minimum(energy_high, material_high) >= truth - guard)
    combined = np.minimum(energy_high, material_high)
    # The material-only client receives a member in raw pressure units. An admissible
    # horizontal flux upper-bounds the nominal pressure used to set the guard.
    nominal_upper = 1 / (1 / (1 / material).mean(axis=1)).mean()
    assert nominal <= nominal_upper * (1 + guard)
    purchases = dict(material=buy(pressure_upper, nominal * truth, guard * nominal_upper, pressure_upper),
                     energy=buy(energy_high, truth, guard, energy_high),
                     both=buy(combined, truth, guard, combined))
    return dict(nominal=float(nominal), hit=hit.tolist(), material_lo=material_low.tolist(),
                material_hi=material_high.tolist(), purchases=purchases,
                unique=bool(np.sort(truth)[-1] - np.sort(truth)[-2] > 2 * guard))


def run(alternate):
    started, wall = process_time(), perf_counter()
    engine = Plenum() if alternate else Independent(N)
    results = []
    for entry, material_entry in zip(panels(), materials(), strict=True):
        name, index, row, _, _, truth, assembly = entry
        rock, position, digest, a = material_entry
        assert (rock, position, digest) == (name, index, row.get('window_sha', row.get('hash')))
        assert process_time() - started < 90
        out = recover(row, np.asarray(truth), assembly, a, engine)
        results.append(dict(rock=rock, index=index, **out))
    assert len(results) == 229 and process_time() - started < 90
    if alternate:
        tied_orders = 0
        for row, ref in zip(results, read_results(), strict=True):
            for key in ('nominal', 'hit', 'material_lo', 'material_hi'):
                np.testing.assert_allclose(row[key], ref[key], rtol=1e-7, atol=1e-11)
            for key in ('rock', 'index', 'unique'):
                assert row[key] == ref[key]
            energy = 1 + np.asarray(ref['hit'])
            material = np.asarray(ref['material_hi'])
            for method, upper in zip(METHODS, (material, energy, np.minimum(material, energy)), strict=True):
                a, b = row['purchases'][method], ref['purchases'][method]
                assert sorted(a) == sorted(b)
                if a != b:
                    tied_orders += 1
                    np.testing.assert_allclose(upper[a], upper[b], atol=1e-8, rtol=0)
        print('Same purchased members in all arms; within-guard order changes:', tied_orders)
    else:
        PATH.write_bytes(gzip.compress(json.dumps(results, separators=(',', ':')).encode(), mtime=0))
    print(f'229 nominal solves, CPU {process_time()-started:.3f} s, wall {perf_counter()-wall:.3f} s')


def read_results():
    with gzip.open(PATH, 'rt') as stream:
        return json.load(stream)


def measures(row, opt, truth, assembly, result):
    truth = np.asarray(truth)
    hit = np.asarray(result['hit'])
    full = top_means(1 / (1 - hit / 2))
    direct = top_means(truth)
    guard = max(assembly, 1e-8)
    split = 1 + np.asarray(opt['tail_bounds']) / UNIT
    eps = 2 * row['rounding_l1'] + guard
    regional_lo = np.maximum(0, full - split[:, 1] - eps)
    regional_hi = full - split[:, 0] + eps
    assert np.all(regional_hi >= regional_lo)
    redistribution = direct - full
    assert (redistribution > -guard).all()
    combined = top_means(np.maximum(1 / (1 - hit / 2), result['material_lo']))
    closed_fraction = np.divide(combined - full, redistribution, out=np.zeros_like(full),
                                where=redistribution > guard)
    assert (closed_fraction >= -1e-12).all() and (combined <= direct + guard).all()
    return np.stack((regional_lo, regional_hi, redistribution, redistribution-guard > regional_hi,
                     regional_lo > redistribution+guard, closed_fraction, combined > full+guard), axis=1)


def summary():
    grouped = {}
    counts = {}
    for entry, result in zip(panels(), read_results(), strict=True):
        name, i, row, opt, _, truth, assembly = entry
        assert (name, i) == (result['rock'], result['index'])
        values = measures(row, opt, truth, assembly, result)
        purchases = [len(result['purchases'][method]) for method in METHODS]
        for label in (name, 'Sandstone CT' if name.startswith('S') else 'SPE10'):
            grouped.setdefault(label, []).append(values)
            counts.setdefault(label, []).append([*purchases, result['unique']])
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['source', 'n', 'tail', 'regional_med_lo_pct', 'regional_med_hi_pct',
                  'redistribution_med_pct', 'redistribution_larger', 'regional_larger',
                  'redistribution_larger_all_tails', 'median_pct_residual_closed_by_columns', 'columns_improve_tail',
                  'material_queries', 'energy_queries', 'both_queries', 'unique_winners'])
    for name, items in grouped.items():
        all_tails = np.stack(items)
        totals = np.sum(counts[name], axis=0)
        for k in TAILS:
            vals = all_tails[:, k - 1]
            med = np.median(vals, axis=0) * 100
            out.writerow([name, len(items), k, *[f'{x:.8f}' for x in med[:3]],
                          int(vals[:, 3].sum()), int(vals[:, 4].sum()),
                          int(all_tails[:, :, 3].all(axis=1).sum()), f'{med[5]:.8f}', int(vals[:, 6].sum()), *totals])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('run', 'alternate', 'summary'))
    mode = parser.parse_args().mode
    if mode == 'summary':
        summary()
    else:
        run(mode == 'alternate')
