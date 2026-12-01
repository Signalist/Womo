"""Price the same fixed-geometry worst pressure regardless of which record was exposed."""
import csv
import json
import sys

import numpy as np

from fixed_geometry import buy, read_results
from local import COLS, M, Q
from pressure_gap import panels, read
from read_one import MENU, condition
from read_one_study import DEV, LOCK


def regional_upper(row):
    columns = row.get('columns', COLS)
    upper = np.asarray([1+(row['background'][j]+sum(q for q, C in zip(row['mass'], columns, strict=True)
                                                     if j in C or j-1 in C))/Q for j in range(M)])
    return upper, 1e-8 + row['rounding_l1']


def queries(row, truth):
    upper, guard = regional_upper(row)
    assert np.all(truth <= upper+guard)
    purchases = buy(upper, truth, guard, upper)
    # In descending upper-bound order every member still compatible with the
    # observed maximum must be inspected, including ties within the guard.
    assert len(purchases) == np.count_nonzero(upper + guard >= truth.max())
    return len(purchases)


def main():
    choices = {(r['source'],r['index']):r for r in read(DEV.name)}
    fixed = json.loads(LOCK.read_text())['location']
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['source','index','eligible','coarse','priced','fixed','largest',
                  'full_energy','scan','best_single_read_in_hindsight'])
    for record, full in zip(panels(), read_results(), strict=True):
        name,i,row,_,_,actual,_ = record
        assert (name,i) == (full['rock'],full['index'])
        truth = np.asarray(actual)
        before = queries(row,truth)
        d = choices.get((name,i))
        prices = [before]*3
        best = ''
        if d:
            all_counts = [
                queries(condition(row, location, result['value']), truth)
                for location, result in zip(MENU, d['reads'], strict=True)
            ]
            prices = [all_counts[i] for i in (d['policy']['priced'], fixed, d['policy']['largest'])]
            best = min(all_counts)
        out.writerow([name,i,int(d is not None),before,*prices,len(full['purchases']['energy']),M,best])


if __name__ == '__main__':
    main()
