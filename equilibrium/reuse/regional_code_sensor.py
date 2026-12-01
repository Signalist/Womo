"""Diagnose bounded local sensor error separately from encoding and pressure scale."""
import csv
from fractions import Fraction as F
from math import ceil
from time import process_time

from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, UNIT, read
from read_one import LIMIT, MENU
from regional_code_transfer import cohort, sensitivity
from regional_mesh import materials, refined
from regional_read_codes import GRID, Oscillation, compile_common
from regional_rocks import fields

ERRORS = (0,1,2,3,4,8)
SCALES = [('known',F(1)),('0.01pct',F(9999,10001))]


def save(name, rows):
    with (HERE/name).open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def frozen_envelopes():
    records = read('regional-code-envelopes.json.gz')['rows']
    rows = []
    stride = GRID//64
    for scale,ratio in SCALES:
        pack = None
        for d in ERRORS:
            estimator = Oscillation(records,ratio,pad=d)
            max_exact,position = max((estimator.failing(s,s)[0],s) for s in range(GRID+1))
            uniform_lower = max(estimator.failing(j,j+stride)[0] for j in range(0,GRID,stride))
            uniform_upper = max(estimator.upper(j,j+stride)[0] for j in range(0,GRID,stride))
            if max_exact>LIMIT:
                lower = upper = ''
                six_status = 'impossible with exact symbol'
            else:
                lower = len(estimator.pack())+1
                cuts = estimator.cover()
                upper = len(cuts)-1 if cuts else ''
                assert not upper or lower<=upper
                if upper and upper<=64:
                    six_status = 'sufficient'
                    pack = d,cuts
                elif lower>64:
                    six_status = 'insufficient'
                else:
                    six_status = 'unclassified'
            rows.append(dict(scale=scale,noise_index=d,noise=str(F(d,GRID)),exact_read_lower=max(0,max_exact),
                             witness_reply=str(F(position,GRID)),lower_symbols=lower,upper_symbols=upper,
                             any_six_bits=six_status,uniform64_lower=uniform_lower,
                             uniform64_upper=uniform_upper))
        assert pack
        d,cuts = pack
        compile_common(records,cuts,retention=ratio,pad=d,filename=f'regional-noise-{scale}.bin')
        print(scale,'largest tested noise with packed certificate:',F(d,GRID),flush=True)
    save('regional-code-sensor.csv',rows)


def public_records():
    for site,a in materials():
        for factor in (1,2,4):
            row,raw,_ = refined(a,factor)
            yield (site,32*factor,'source','fixed'),row,raw
    engines = {'head':Independent(N),'flow':Plenum()}
    for identity,a in cohort():
        site,face,idx,_,_,digest = identity
        row,raw = fields(engines,a)
        yield (site,N,'holdout',f'{face}/{idx}/{digest}'),row,raw


def public_bounds():
    rows = []
    for identity,row,raw in public_records():
        site,grid,split,record = identity
        for rid,column in ((59,29),(61,31)):
            models = list(sensitivity(row,raw,MENU[rid]))
            for scale,retention in SCALES:
                for d in ERRORS:
                    width = min(F(1),F(1,64)+2*F(d,GRID))
                    upper = max(ceil(UNIT*(slope*width+(1-retention)*peak)) for slope,peak in models)
                    rows.append(dict(site=site,grid=grid,split=split,record=record,column=column,
                                     scale=scale,noise_index=d,upper=upper,
                                     sufficient=int(upper<=LIMIT)))
    assert len(rows)==84*len(SCALES)*len(ERRORS)
    save('regional-code-sensor-public.csv',rows)


if __name__=='__main__':
    start = process_time()
    frozen_envelopes()
    public_bounds()
    cpu = process_time()-start
    assert cpu<=120
    print('CPU',round(cpu,2),'seconds; no pressure optimization or blockage solves')
