"""Development oracle and a preregistered spatial holdout from the SPE10 model."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import sys
from time import perf_counter, process_time

import numpy as np

from absolute import PATH, records
from fixed_geometry import Independent, N, Plenum, materials, nominal_field
from pressure_gap import HERE, read
from read_one import (LIMIT, MENU, condition, evaluate, fresh, label, observe, physical_label,
                      policies, price, state)
from spe10 import reservoir

DEV = HERE / 'read-one-development.json.gz'
TEST = HERE / 'read-one-holdout.json.gz'
LOCK = HERE / 'read-one-fixed.json'
ROCKS = HERE / 'read-one-rocks.json.gz'
ORACLE = HERE / 'read-one-hindsight.json.gz'


def write(path, obj):
    temp = path.with_suffix('.part')
    temp.write_bytes(gzip.compress(json.dumps(obj, separators=(',', ':')).encode(), mtime=0))
    temp.replace(path)


def local_result(row, cert, field, check_field, idx, stored=None, verify=False):
    choice = MENU[idx]
    value = observe(field, row, choice)
    assert value == observe(check_field, row, choice)
    if verify:
        assert stored is not None
        sub = condition(row, choice, value)
        screened, _ = price(sub, cert, choice)
        assert (label(screened) == 'unresolved') == (stored['refined'] is not None)
    item = evaluate(row, cert, choice, value, None if stored is None else stored['refined'])
    item['physical'] = physical_label(condition(row, choice, value), item['bounds'])
    if verify:
        assert stored == item
    return item


def pair_fields(material, head, flux):
    p, field = nominal_field(head, material)
    q, other = nominal_field(flux, material)
    np.testing.assert_allclose(p, q, rtol=1e-7, atol=0)
    np.testing.assert_allclose(field, other, rtol=1e-6, atol=1e-10)
    assert abs(field.sum()-1) < 1e-8 and abs(other.sum()-1) < 1e-8
    row, independently = state(field), state(other)
    assert row['mass'] == independently['mass'] and row['background'] == independently['background']
    return row, field, other


def development(verify):
    archive = read(DEV.name) if verify else []
    head, flux = Independent(N), Plenum()
    outputs = []
    lp = 0
    start, wall = process_time(), perf_counter()
    for entry, mat, absolute in zip(records(), materials(), read(PATH.name), strict=True):
        name, i, original, _, _, affine = entry
        if absolute['optimum_lower'] <= LIMIT:
            continue
        assert (name, i) == mat[:2] == (absolute['rock'], absolute['index'])
        row, field, other = pair_fields(mat[-1], head, flux)
        assert row['mass'] == original['mass'] and row['background'] == original['background']
        cert = dict(individual=affine['individual'], joint=absolute['proposal']['joint'])
        policy = policies(row, cert['joint'])
        items = []
        for idx in range(len(MENU)):
            assert process_time() - start < 900 and lp < 50000
            stored = archive[len(outputs)]['reads'][idx] if verify else None
            item = local_result(row, cert, field, other, idx, stored, verify)
            lp += 34 * int(not verify and item['refined'] is not None)
            items.append(item)
        result = dict(source=name, index=i, material_hash=mat[2], policy=policy, reads=items)
        if verify:
            assert archive[len(outputs)] == result
        outputs.append(result)
        print('dev', name, i, Counter(label(s['bounds']) for s in items), 'elapsed CPU', round(process_time()-start,1),
              flush=True)
    assert len(outputs) == 18 and len(outputs)*len(MENU) <= 1300 and lp <= 50000
    if not verify:
        write(DEV, outputs)
    print('development LPs', lp, 'CPU', round(process_time()-start,3), 'wall', round(perf_counter()-wall,3))


def fixed_location():
    rows = read(DEV.name)
    def rank(idx):
        results = [r['reads'][idx]['bounds'] for r in rows]
        return (-sum(hi <= LIMIT for _,hi in results), sum(min(2*LIMIT, hi) for _,hi in results), idx)
    idx = min(range(len(MENU)), key=rank)
    return dict(location=idx, group=MENU[idx][0], column=MENU[idx][1], certified_passes=-rank(idx)[0],
                capped_total=rank(idx)[1], development_sha256=hashlib.sha256(DEV.read_bytes()).hexdigest())


def windows():
    raw = reservoir()
    for i, layer in enumerate(raw[0, :, 32:64, 22:38]):
        assert (layer>0).all() and np.array_equal(layer, raw[1, i, 32:64, 22:38])
        digest = hashlib.sha256(layer.astype('<f8').tobytes()).hexdigest()
        material = np.repeat(layer, 2, axis=1) / np.sqrt(layer.min()*layer.max())
        yield ('Tarbert' if i<35 else 'Upper Ness'), i+1, digest, material


def rock_windows():
    from development import section
    from service import volume
    for name, offset in [('berea',200), ('bei',400)]:
        raw = volume(name)
        for i in range(16):
            matrix, info = section(raw[offset:], name, i)
            yield name, i, info['hash'], matrix


def holdout(verify, rocks=False):
    lock = json.loads(LOCK.read_text())
    assert lock == fixed_location()
    path = ROCKS if rocks else TEST
    archive = read(path.name) if verify else []
    start, wall = process_time(), perf_counter()
    head, flux = Independent(N), Plenum()
    outputs = []
    lp = 0
    cpu_cap, lp_cap = (160, 6000) if rocks else (420, 20000)
    for i,(name, index, digest, material) in enumerate(rock_windows() if rocks else windows()):
        assert process_time() - start < cpu_cap and lp < lp_cap
        row, field, other = pair_fields(material, head, flux)
        cert = archive[i]['coarse'] if verify else fresh(row)
        lp += 34 * int(not verify)
        bounds, _ = price(row, cert)
        result = dict(source=name, index=index, material_hash=digest,
                      row=row, coarse=cert, bounds=bounds, physical=physical_label(row, bounds),
                      policy={}, reads={})
        if label(bounds) == 'fail':
            result['policy'] = dict(**policies(row, cert['joint']), fixed=lock['location'])
            for idx in sorted(set(result['policy'].values())):
                stored = archive[i]['reads'][str(idx)] if verify else None
                item = local_result(row, cert, field, other, idx, stored, verify)
                lp += 34 * int(not verify and item['refined'] is not None)
                result['reads'][str(idx)] = item
        if verify:
            assert archive[i] == result
        outputs.append(result)
        if (i+1)%10 == 0:
            print('holdout',i+1,'elapsed CPU',round(process_time()-start,1),flush=True)
    assert len(outputs) == (32 if rocks else 85) and lp <= lp_cap
    if not verify:
        write(path, outputs)
    print('holdout LPs',lp,'CPU',round(process_time()-start,3),'wall',round(perf_counter()-wall,3))


def hindsight(verify):
    archive = read(ORACLE.name) if verify else []
    start = process_time()
    head, flux = Independent(N), Plenum()
    outputs = []
    calls = 0
    for data, parent in zip(windows(), read(TEST.name), strict=True):
        if label(parent['bounds']) != 'fail':
            continue
        name, i, digest, material = data
        assert (name, i, digest) == (parent['source'],parent['index'],parent['material_hash'])
        row, field, other = pair_fields(material, head, flux)
        items = []
        for idx in range(len(MENU)):
            assert process_time()-start < 900 and calls < 45000
            previous = parent['reads'].get(str(idx))
            stored = archive[len(outputs)]['reads'][idx] if verify else previous
            item = local_result(row, parent['coarse'], field, other, idx, stored, verify or previous is not None)
            if previous is not None:
                assert item == previous
            calls += 34 * int(not verify and previous is None and item['refined'] is not None)
            items.append(item)
        result = dict(source=name, index=i, reads=items)
        if verify:
            assert result == archive[len(outputs)]
        outputs.append(result)
    assert len(outputs) == 15 and calls <= 45000
    if not verify:
        write(ORACLE, outputs)
    print('hindsight LPs', calls, 'CPU', round(process_time()-start,3))

def summary():
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['panel','source','index','coarse','policy','group','column','read','lower','upper','decision','rounding_check'])
    fixed = json.loads(LOCK.read_text())['location']
    for r in read(DEV.name):
        for name, idx in dict(**r['policy'], fixed=fixed).items():
            v = r['reads'][idx]
            writer.writerow(['development',r['source'],r['index'],'fail',name,*MENU[idx],v['value'],
                             *v['bounds'],label(v['bounds']),v['physical']])
    for panel, path in [('holdout',TEST), ('rocks',ROCKS)]:
        for r in read(path.name):
            if not r['reads']:
                writer.writerow([panel,r['source'],r['index'],label(r['bounds']),'none','','','',
                                 *r['bounds'],label(r['bounds']),r['physical']])
            for name, idx in r['policy'].items():
                v = r['reads'][str(idx)]
                writer.writerow([panel,r['source'],r['index'],'fail',name,*MENU[idx],v['value'],
                                 *v['bounds'],label(v['bounds']),v['physical']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('development','verify-development','lock','holdout','verify-holdout',
                                        'rocks','verify-rocks','hindsight','verify-hindsight','summary'))
    mode = parser.parse_args().mode
    if mode.endswith('development'):
        development(mode.startswith('verify'))
    elif mode.endswith('holdout'):
        holdout(mode.startswith('verify'))
    elif mode.endswith('rocks'):
        holdout(mode.startswith('verify'), rocks=True)
    elif mode.endswith('hindsight'):
        hindsight(mode.startswith('verify'))
    elif mode == 'lock':
        LOCK.write_text(json.dumps(fixed_location(), indent=2)+'\n')
    else:
        summary()
