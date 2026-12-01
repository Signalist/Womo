"""Emit one jointly verified policy-complexity classification per rock section."""
import csv
import gzip
import json
import sys
from fractions import Fraction as F

from pressure_gap import HERE


def main():
    with gzip.open(HERE/'pair-rocks.json.gz','rt') as stream:
        rows=json.load(stream)['rows']
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(('core','plane','z','worst_affine','top2_affine','shared_affine','pinned_hinge',
                'free_hinge','minimum_pieces','disclosure_crossing','verified_upper_percent'))
    for row in rows:
        records=list(row['assemblies'].values())
        a,b=records
        assert a['primary']==b['primary'] and a['free']['status']==b['free']['status']
        worst,two,shared,pinned=a['primary']
        free=a['free']['status']
        pieces=1 if shared=='pass' else 2 if shared=='fail' and free=='pass' else 3 if free=='fail' else ''
        crossing=int(worst==two=='pass' and shared=='fail')
        # For three pieces, balancing the pair is exact for all targets and replies.
        if pieces==3:
            bound=0.
        elif pieces in (1,2):
            j=2 if pieces==1 else 4
            bound=100*float(max(F(d['checks'][j]['exact_upper']) for d in records))
        else:
            bound=None
        w.writerow((row['core'],row['index'],row['z'],worst,two,shared,pinned,free,pieces,crossing,
                    '' if bound is None else f'{bound:.10f}'))


if __name__=='__main__':
    main()
