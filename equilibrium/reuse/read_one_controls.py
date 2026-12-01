"""Post-registration adaptive comparators, and conditional results on the late-resolved layer."""
import csv
from fractions import Fraction as F
import json
from statistics import median
import sys
from time import perf_counter_ns

from absolute import PATH, records
from local import COLS, Q
from pressure_gap import HERE, read
from read_one import MENU, label, policies
from read_one_precision import exact_price, sharpen
from read_one_study import (DEV, LOCK, ORACLE, ROCKS, TEST, Independent, N, Plenum, local_result,
                            nominal_field, rock_windows, windows, write)

LATE = HERE / 'read-one-layer49.json.gz'


def late_case():
    material = next(mat[-1] for mat in windows() if mat[1] == 49)
    field, other = [nominal_field(s,material)[1] for s in (Independent(N), Plenum())]
    parent = read(TEST.name)[48]
    assert parent['index'] == 49 and label(parent['bounds']) == 'unresolved'
    row, cert = parent['row'],parent['coarse']
    joints,individual = sharpen(row,cert)
    mass,b = [[F(v,Q) for v in row[k]] for k in ('mass','background')]
    lo = max(exact_price(row,mass,b,c,extra=individual)[0] for c in joints)
    assert label([lo,parent['bounds'][1]]) == 'fail'
    result = dict(source=parent['source'], index=49, bounds=[lo,parent['bounds'][1]],
                  policy=dict(**policies(row,cert['joint']),fixed=json.loads(LOCK.read_text())['location']),
                  reads=[local_result(row,cert,field,other,i) for i in range(len(MENU))])
    write(LATE,result)


def disagreement(row,cert):
    joint = cert['joint']
    active = [cert['individual'][k-1]['x'] for k,_,_ in joint['mixture']]
    x = joint['x']
    def rank(idx):
        g,c = MENU[idx]
        j = sum(map(len,COLS[:g])) + COLS[g].index(c)
        return max(abs(x[j]-a[j]) for a in active), row['mass'][g], -idx
    return max(range(len(MENU)),key=rank)


def nearest(key,row,library):
    record = row['mass'] + row['background']
    return min((sum(abs(a-b) for a,b in zip(record,vector,strict=True)),other,idx)
               for other,vector,idx in library if key != other)[-1]


def main():
    original = {(r[0],r[1]): r for r in records()}
    abs_records = {(r['rock'],r['index']):r for r in read(PATH.name)}
    dev = read(DEV.name)
    test = {r['index']:r for r in read(ORACLE.name)}
    late = read(LATE.name)
    fixed = json.loads(LOCK.read_text())['location']
    library = []
    for r in dev:
        key = r['source'],r['index']
        row = original[key][2]
        best = min(range(len(MENU)),key=lambda idx:(r['reads'][idx]['bounds'][1],idx))
        library.append((key,row['mass']+row['background'],best))
    cases = []
    for r in dev:
        key = r['source'],r['index']
        source = original[key]
        cert = dict(individual=source[-1]['individual'],joint=abs_records[key]['proposal']['joint'])
        cases.append(('development',key,source[2],cert,r['reads'],None))
    for r in read(TEST.name):
        i = r['index']
        if i in test or i == late['index']:
            values = (late if i==late['index'] else test[i])['reads']
            cases.append(('late' if i==49 else 'holdout',(r['source'],i),r['row'],r['coarse'],values,None))
    for r,mat in zip(read(ROCKS.name),rock_windows(),strict=True):
        if r['reads']:
            cases.append(('rocks',mat[:2],r['row'],r['coarse'],r['reads'],mat[-1]))
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['panel','source','index','policy','group','column','lower','upper','decision','rounding_check'])
    timings = {k:[] for k in ('priced','disagreement','nearest')}
    for panel,key,row,cert,items,material in cases:
        def location(method):
            if method == 'priced':
                return policies(row,cert['joint'])['priced']
            if method == 'nearest':
                return nearest(key,row,library)
            return disagreement(row,cert)
        choices = {}
        for rep in range(5):
            order = list(timings)
            for method in order[rep%3:]+order[:rep%3]:
                start = perf_counter_ns()
                idx = location(method)
                elapsed = (perf_counter_ns()-start)/1e6
                if panel == 'holdout':
                    timings[method].append(elapsed)
                assert choices.setdefault(method,idx) == idx
        choices.update(fixed=fixed,largest=policies(row,cert['joint'])['largest'])
        if material is not None:
            field,other = [nominal_field(s,material)[1] for s in (Independent(N),Plenum())]
        for method,idx in choices.items():
            if isinstance(items,list):
                value = items[idx]
            elif str(idx) in items:
                value = items[str(idx)]
            else:
                value = local_result(row,cert,field,other,idx)
            writer.writerow([panel,*key,method,*MENU[idx],*value['bounds'],label(value['bounds']),value['physical']])
    print('15 heldout failures, median selection ms over five repeats per record:',{
        k:round(median(v),3) for k,v in timings.items()},file=sys.stderr)


if __name__ == '__main__':
    if sys.argv[1:] == ['late']:
        late_case()
    else:
        main()
