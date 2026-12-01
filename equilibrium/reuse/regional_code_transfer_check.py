"""Directly reoptimize the previously reported bins of the transfer failures."""
import csv
from fractions import Fraction as F
from math import floor
from time import process_time

from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, UNIT, read
from read_one import LIMIT, MENU
from regional_code_transfer import cohort
from regional_read_codes import GRID, Oscillation
from regional_read_precision import fit_interval
from regional_rocks import fields


def pooled_uniform(transfer):
    source = read('regional-code-envelopes.json.gz')['rows']
    results = []
    for shared,ratio,arm in [('known',F(1),'uniform64_at37'),
                             ('0.01pct',F(9999,10001),'uniform64_at57')]:
        estimator = Oscillation(source,ratio)
        stride = GRID//64
        source_cap = max(estimator.upper(i,i+stride)[0] for i in range(0,GRID,stride))
        saved = [int(r['upper']) for r in transfer if r['arm']==arm]
        assert len(source)==12 and len(saved)==72 and max(source_cap,max(saved))<=LIMIT
        results.append(dict(scale=shared,source_cases=len(source),holdout_cases=len(saved),bins=64,
                            source_upper=source_cap,holdout_upper=max(saved)))
    with (HERE/'regional-code-transfer-uniform.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\\n')
        w.writeheader()
        w.writerows(results)


def main():
    budget = dict(start=process_time(),lp=0,limit=800,seconds=60)
    with (HERE/'regional-code-transfer.csv').open() as stream:
        transfer = list(csv.DictReader(stream))
    failures = [r for r in transfer if r['status']=='failed']
    pooled_uniform(transfer)
    engines = {'head':Independent(N),'flow':Plenum()}
    cases = {}
    for identity, a in cohort():
        site,source,idx,_,_,sha = identity
        key = (site,source,str(idx),sha)
        if any(key==tuple(r[n] for n in ('site','source','index','sha256')) for r in failures):
            cases[key] = fields(engines,a)
    results = []
    for item in failures:
        key = tuple(item[n] for n in ('site','source','index','sha256'))
        row,raw = cases[key]
        loc = MENU[59 if item['column']=='29' else 61]
        a,b = F(item['worst_left']),F(item['worst_right'])
        k = int(item['worst_target'])
        ratio = {'shared37':F(1),'shared57':F(9999,10001)}[item['arm']]
        al = fit_interval(row,loc,(a,a),raw,k,budget)
        bl = fit_interval(row,loc,(b,b),raw,k,budget)
        inner = fit_interval(row,loc,(a,b),raw,k,budget)
        gap = min(floor(max(al[n][0],bl[n][0])-ratio*inner[n][1]+(1-ratio)*UNIT) for n in raw)
        results.append(dict(site=key[0],source=key[1],index=key[2],sha256=key[3],column=item['column'],
                            arm=item['arm'],k=k,left=str(a),right=str(b),lower=gap,
                            strict=int(gap>LIMIT)))
    with (HERE/'regional-code-transfer-check.csv').open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    print('Directly reoptimized',len(results),'bins, verified',sum(r['strict'] for r in results),
          'strict failures;',budget['lp'],'LPs;',round(process_time()-budget['start'],2),'CPU s')


if __name__=='__main__':
    main()
