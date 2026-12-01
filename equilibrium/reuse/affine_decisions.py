"""Combine constructive and excluding evidence at the location and layer levels."""
from collections import defaultdict
import csv
import sys

from pressure_gap import HERE,read
from read_one import LIMIT


def decisions():
    with (HERE/'affine-panel.csv').open() as f:
        rows=list(csv.DictReader(f))
    fixes={(r['index'],r['location']):r for r in read('affine-positive.json.gz')}
    locations=defaultdict(list)
    for row in rows:
        positive=fixes.get((row['record'],int(row['location']))) if row['panel']=='reservoir' else None
        saved=row['best_tested_affine_upper']
        caps=[int(saved)] if saved else []
        if positive:
            caps.append(positive['caps'][row['assembly']])
        lows=[int(row['half_lower']),int(row['strong_lower'] or '0')]
        verdict='excluded' if max(lows)>LIMIT else 'undetermined'
        if caps:
            assert min(caps)>=max(lows)
            if min(caps)<=LIMIT:
                verdict='affine_suffices'
        row.update(decision=verdict,lower=max(lows),upper=min(caps) if caps else None)
        locations[row['panel'],row['source'],row['record'],row['location']].append(row)
    result=defaultdict(list)
    for (panel,source,record,idx),v in locations.items():
        assert {r['assembly'] for r in v}=={'head','flow','digital'}
        assert len({r['decision'] for r in v})==1
        result[panel,source,record].append(v[0])
    return result


def main():
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['panel','source','record','guaranteed_reads_tested','affine_impossible',
                     'affine_suffices','undetermined','across_tested_reads'])
    for key,rs in decisions().items():
        counts=[sum(r['decision']==k for r in rs) for k in ('excluded','affine_suffices','undetermined')]
        verdict='nonlinear_required' if counts[0]==len(rs) else ('affine_suffices' if counts[1] else 'undetermined')
        writer.writerow([*key,len(rs),*counts,verdict])


if __name__=='__main__':
    main()
