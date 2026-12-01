"""Run the frozen MADE-site outcrop and borehole-informed conductivity transfer."""
from hashlib import sha256
from time import process_time
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE
from read_one import LIMIT, MENU
from read_one_study import write
from regional_bolstern_policy import remote
from regional_calibrate import competitors, witnesses
from regional_feasibility import investigate
from regional_fit import references
from regional_joint_pair import charges, solve
from regional_rocks import fields, test


URL = 'https://zenodo.org/records/2545587/files/TrainingImages_MADEsite.mat?download=1'
DIGEST = '31dedf047b2bb20711944435031f68691b714c1edd42e93fa828daa575c6e119'
MAPS = {'TIlog10K_outc': (500, 500), 'TIlog10K_lito': (1000, 2600)}
READS = ((59, 8), (61, 21))


def tiles():
    path = HERE.parents[1] / '.cache' / 'analog-sections' / 'TrainingImages_MADEsite.mat'
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=60) as stream:
            payload = stream.read()
        assert sha256(payload).hexdigest() == DIGEST
        pending = path.with_suffix('.pending')
        pending.write_bytes(payload)
        pending.replace(path)
    assert sha256(path.read_bytes()).hexdigest() == DIGEST
    maps = loadmat(path, variable_names=tuple(MAPS))
    for name, shape in MAPS.items():
        material = maps[name]
        assert material.shape == shape
        by_dimension = [np.linspace(0, size - N, min(4, size // N), dtype=int) for size in shape]
        for y in by_dimension[0]:
            for x in by_dimension[1]:
                tile = material[y:y + N, x:x + N]
                conductivity = np.power(10., tile)
                assert tile.shape == (N, N) and np.isfinite(conductivity).all() and conductivity.min() > 0
                fingerprint = sha256(tile.astype('<f8').tobytes()).hexdigest()
                normalized = conductivity / np.sqrt(conductivity.min() * conductivity.max())
                yield name, int(y), int(x), fingerprint, normalized


def evaluate(row, raw, read, group, budget):
    loc = MENU[read]
    q = row['mass'][loc[0]]
    midpoint = q // 2
    nodes = sorted({j * q // 16 for j in range(17)})
    refs = references(row, loc, nodes, budget)
    common = test(row, loc, raw, refs, budget, 'affine', (1, 2))
    result = dict(read=read, group=group, common=common, status='unresolved')
    if common['status'] == 'pass':
        result['status'] = 'shared affine passes'
        return result

    cuts = [dict(s=s, k=k) for s in (0, midpoint) for k in (1, 2)]
    bounds_refs = competitors(row, loc, cuts, budget)
    serialized = witnesses('MADE', 0, read, bounds_refs)['comparators']
    proof = solve(row, loc, group, serialized)
    budget['lp'] += 1
    bounds = charges(row, loc, group, proof, serialized, raw)
    result['exclusion'] = dict(bounds=bounds, witnesses=serialized, proof=proof)
    result['separate'] = [test(row, loc, raw, refs, budget, 'affine', (k,)) for k in (1, 2)]
    necessary = min(bounds_pair[0] for bounds_pair in bounds.values()) > LIMIT
    if read == 59:
        policy = remote(row, loc, raw, refs, budget)
        result['construction'] = policy
        sufficient = policy is not None
    else:
        local_budget = dict(budget, lp=0, max_lp=min(600, budget['max_lp'] - budget['lp']))
        construction = investigate(row, raw, read, local_budget)
        budget['lp'] += local_budget['lp']
        result['construction'] = construction
        sufficient = construction['status'] == 'region alone'
    if necessary and sufficient:
        result['status'] = 'region alone necessary and sufficient'
    elif necessary:
        result['status'] = 'region necessary'
    elif sufficient:
        result['status'] = 'region alone sufficient'
    return result


def main():
    start = process_time()
    engines = {'head': Independent(N), 'flow': Plenum()}
    budget = dict(start=start, cpu_cap=900, max_lp=24000, lp=0)
    results = []
    complete = True
    for name, y, x, fingerprint, material in tiles():
        row, raw = fields(engines, material)
        record = dict(model=name, y=y, x=x, sha256=fingerprint, reads=[])
        for read, group in READS:
            try:
                if budget['lp'] >= budget['max_lp'] or process_time() - start >= budget['cpu_cap']:
                    raise TimeoutError('MADE budget')
                record['reads'].append(evaluate(row, raw, read, group, budget))
            except TimeoutError:
                record['reads'].append(dict(read=read, group=group, status='budget unresolved'))
                complete = False
                break
        results.append(record)
        print(name, y, x, [result['status'] for result in record['reads']], budget['lp'],
              round(process_time() - start, 2), flush=True)
        if not complete:
            break
    write(HERE / 'regional-made.json.gz', dict(source_sha256=DIGEST, rows=results, complete=complete,
                                             solves=2 * len(results), lp=budget['lp'],
                                             cpu=round(process_time() - start, 2)))


if __name__ == '__main__':
    main()
