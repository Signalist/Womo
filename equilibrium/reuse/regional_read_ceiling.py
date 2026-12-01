"""Compute the most an unconditional single local read can save with the frozen screen."""
import csv
from hashlib import sha256
from time import process_time

import numpy as np

from aquifer_sources import windows
from fixed_geometry import MASK, buy, nominal_field
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, read
from read_one import MENU, condition, observe, state
from read_one_pressure import queries


def main():
    start = process_time()
    engines = (Independent(N), Plenum())
    rows = []
    for source, saved in zip(windows(), read('aquifer-results.json.gz'), strict=True):
        site, face, y, x, raw = source
        digest = sha256(raw.astype('<f8').tobytes()).hexdigest()
        assert (site, face, y, x, digest) == tuple(saved[k] for k in ('site','face','z','x','sha256'))
        material = raw/np.sqrt(raw.min()*raw.max())
        by_assembly = []
        for engine, name in zip(engines, ('head','flow'), strict=True):
            nominal, field = nominal_field(engine, material)
            trace = saved['physical']
            truth = np.asarray(trace[name])
            np.testing.assert_allclose(nominal,trace['nominal'][name=='flow'],rtol=1e-8,atol=0)
            row = state(field)
            assert all(row[k] == saved['row'][k] for k in ('mass','background'))
            full_upper = 1+np.sum((MASK<1)*field,axis=(1,2))
            assert np.all(truth <= full_upper+1e-8)
            assert queries(row,truth) == trace['coarse']
            assert len(buy(full_upper,truth,1e-8,full_upper)) == trace['full']
            counts = []
            for loc in MENU:
                value = observe(field,row,loc)
                counts.append(queries(condition(row,loc,value),truth))
            by_assembly.append(counts)
        assert by_assembly[0] == by_assembly[1]
        counts = by_assembly[0]
        rows.append(dict(site=site,face=face,y=y,x=x,sha256=digest,coarse=trace['coarse'],
                         gated=trace['priced'],full=trace['full'],oracle=min(counts),
                         gated_local_reads=int(bool(saved['selections'])),
                         fixed_local_reads=1,oracle_local_reads=1,
                         oracle_idx=counts.index(min(counts)),
                         **{f'read_{i}':n for i,n in enumerate(counts)}))
    assert len(rows) == 100
    for site in ('Herten','Descalvado'):
        other = [r for r in rows if r['site'] != site]
        col = min(range(len(MENU)),key=lambda i:sum(r[f'read_{i}'] for r in other))
        for r in rows:
            if r['site'] == site:
                r['cross_site_idx'],r['cross_site'] = col,r[f'read_{col}']
        these = [r for r in rows if r['site'] == site]
        sums = {k:sum(r[k] for r in these) for k in ('coarse','gated','cross_site','oracle','full')}
        print(site,len(these),col,sums)
    with (HERE/'regional-read-ceiling.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Gated local reads', sum(row['gated_local_reads'] for row in rows),
          'compulsory read per window', len(rows))
    cpu = process_time()-start
    assert cpu <= 120
    print('CPU seconds',round(cpu,2))


if __name__ == '__main__':
    main()
