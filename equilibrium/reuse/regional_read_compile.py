"""Compile sound pressure lower reports from nine reply knots for all 64 bins."""
import argparse
import csv
from fractions import Fraction
from math import floor, ceil
from struct import Struct
from time import process_time

from pressure_gap import HERE, UNIT
from read_one import LIMIT, MENU
from regional_mesh import materials, refined
from regional_read_precision import fit_interval

BINS = 64
SEGMENTS = 8
STEP = 1000  # One 32-bit code in units of 1e-9 of nominal pressure.


def compile_report(row, raw, location, k, budget):
    lines = {name:[] for name in raw}
    knots = [Fraction(j, SEGMENTS) for j in range(SEGMENTS+1)]
    fits = [fit_interval(row,location,(t,t),raw,k,budget,lines=lines) for t in knots]
    for j in range(BINS):
        left,right = Fraction(j,BINS),Fraction(j+1,BINS)
        lower = min(max(floor(UNIT*(v+min(left*d,right*d))) for v,d in planes)
                    for planes in lines.values())
        lower = max(0,lower//STEP)*STEP
        segment = int(left*SEGMENTS)
        upper = max(ceil((1-h)*fits[segment][name][1]+h*fits[segment+1][name][1])
                    for name in raw for t in (left,right) for h in [t*SEGMENTS-segment])
        assert 0<=lower<=upper and lower//STEP < 2**32
        yield dict(bin=j,code=lower//STEP, bound_upper=upper, shortfall_upper=upper-lower)


def write_table(name, rows):
    with (HERE/name).open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def repair():
    budget = dict(start=process_time(),lp=0,limit=600,seconds=80)
    with (HERE/'regional-read-compiled.csv').open() as f:
        failures = [r for r in csv.DictReader(f) if int(r['shortfall_upper'])>LIMIT]
    results = []
    for site, material in materials():
        for factor in (1,2,4):
            grid = 32*factor
            selected = [r for r in failures if r['site']==site and int(r['grid'])==grid]
            if not selected:
                continue
            row,raw,_ = refined(material,factor)
            for entry in selected:
                col,k,bin_id = (int(entry[name]) for name in ('column','k','bin'))
                location = MENU[59 if col==29 else 61]
                left,right = Fraction(bin_id,BINS),Fraction(bin_id+1,BINS)
                a = fit_interval(row,location,(left,left),raw,k,budget)
                b = fit_interval(row,location,(right,right),raw,k,budget)
                u = fit_interval(row,location,(left,right),raw,k,budget)
                lower = max(int(entry['code'])*STEP,min(v[0] for v in u.values())//STEP*STEP)
                upper = min(int(entry['bound_upper']),max(max(a[n][1],b[n][1]) for n in raw))
                assert 0<=lower<=upper and lower//STEP < 2**32
                results.append(dict(**entry, repaired_code=lower//STEP,
                                    repaired_upper=upper, repaired_shortfall=upper-lower))
    assert len(results)==len(failures)
    if results:
        write_table('regional-read-compiled-repair.csv',results)
    print('Rechecked',len(failures),'bins with',budget['lp'],'LPs and',
          round(process_time()-budget['start'],2),'CPU seconds. Remaining:',
          sum(r['repaired_shortfall']>LIMIT for r in results))


def pack():
    """Write 128 little-endian uint32 lower codes per window, mesh and read."""
    with (HERE/'regional-read-compiled.csv').open() as f:
        basis = list(csv.DictReader(f))
    with (HERE/'regional-read-compiled-repair.csv').open() as f:
        corrected = {(r['site'],int(r['grid']),int(r['column']),r['k'],r['bin']):r
                     for r in csv.DictReader(f)}
    tables = {}
    worst = 0
    for row in basis:
        case = row['site'],int(row['grid']),int(row['column'])
        code = (row['k'],row['bin'])
        improved = corrected.pop((*case,*code),None)
        lower = int(improved['repaired_code'] if improved else row['code'])
        loss = int(improved['repaired_shortfall'] if improved else row['shortfall_upper'])
        assert loss <= LIMIT and lower >= 0
        codes = tables.setdefault(case,{})
        assert code not in codes
        codes[code] = lower
        worst = max(worst,loss)
    assert not corrected and len(tables)==12
    encoding = Struct('<'+str(2*BINS)+'I')
    payload = bytearray()
    for _, codes in sorted(tables.items()):
        assert len(codes)==2*BINS
        ordered = [codes[str(k),str(j)] for k in (1,2) for j in range(BINS)]
        encoded = encoding.pack(*ordered)
        assert list(encoding.unpack(encoded))==ordered
        payload.extend(encoded)
    (HERE/'regional-read-compiled.bin').write_bytes(payload)
    print(len(tables),'tables,',encoding.size,'bytes per table, worst loss',worst)


def main():
    budget = dict(start=process_time(),lp=0,limit=2000,seconds=120)
    rows = []
    for site,material in materials():
        for factor in (1,2,4):
            row,raw,_ = refined(material,factor)
            for rid,col in ((59,29),(61,31)):
                start_lp = budget['lp']
                entries = [dict(site=site,grid=32*factor,column=col,k=k,**r) for k in (1,2)
                           for r in compile_report(row,raw,MENU[rid],k,budget)]
                rows.extend(entries)
                print(site,32*factor,col,max(r['shortfall_upper'] for r in entries),
                      'bins within target',sum(r['shortfall_upper']<=LIMIT for r in entries),
                      'LP',budget['lp']-start_lp,flush=True)
    assert len(rows)==12*2*BINS
    write_table('regional-read-compiled.csv',rows)
    print('CPU seconds',round(process_time()-budget['start'],2),'LP',budget['lp'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--repair',action='store_true',help='recheck the initially unresolved bins')
    mode.add_argument('--pack',action='store_true',help='pack only the verified lower reports')
    args = parser.parse_args()
    if args.repair:
        repair()
    elif args.pack:
        pack()
    else:
        main()
