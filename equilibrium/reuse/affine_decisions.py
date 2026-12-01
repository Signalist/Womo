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
    with (HERE/'affine-frontier.csv').open() as stream:
        final={r['assembly']:int(r['upper_units']) for r in csv.DictReader(stream)}
    assert set(final)=={'digital','head','flow'} and max(final.values())<=LIMIT
    locations=defaultdict(list)
    for row in rows:
        positive=fixes.get((row['record'],int(row['location']))) if row['panel']=='reservoir' else None
        saved=row['best_tested_affine_upper']
        caps=[int(saved)] if saved else []
        if positive:
            caps.append(positive['caps'][row['assembly']])
        if (row['panel'],row['record'],row['location'])==('reservoir','80','59'):
            caps.append(final[row['assembly']])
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
    by_case=decisions()
    catalogue=defaultdict(dict)
    with (HERE/'read-guarantees-unrounded.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['panel']=='development':
                continue
            assert row['unrounded']==row['digital'] and row['digital'] in ('pass','fail')
            case=catalogue[row['panel'],row['source'],row['index']]
            status=case.setdefault(row['location'],{})
            status[row['assembly']]=row['digital']
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['panel','source','record','reads_checked','no_general_rule','guaranteed_reads',
                     'affine_impossible_among_guaranteed','affine_suffices','undetermined','across_tested_reads'])
    for key,items in catalogue.items():
        rs=by_case.get(key,[])
        for status in items.values():
            assert set(status)=={'head','flow'} and status['head']==status['flow']
        assert len(items)==(62 if key[0]=='reservoir' else 2)
        assert {j for j,r in items.items() if r['head']=='pass'}=={r['location'] for r in rs}
        counts=[sum(r['decision']==k for r in rs) for k in ('excluded','affine_suffices','undetermined')]
        if not rs:
            verdict='no_guaranteed_read'
        elif counts[0]==len(rs):
            verdict='nonlinear_required'
        else:
            verdict='affine_suffices' if counts[1] else 'undetermined'
        writer.writerow([*key,len(items),len(items)-len(rs),len(rs),*counts,verdict])


if __name__=='__main__':
    main()
