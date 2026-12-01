"""Replay the published fixed-mass-flow blockage masks and pressure means."""
import csv
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1]/'.cache'/'four-channel-blockage'
SOURCE = 'https://jffhmt.avestia.com/2021/'
FILES = {
    'experimental-masks.png': ('image003.png','691faa0b9fb12b0819ab5333a212e9fbb5acef72bcc257af5d7c01d0ea23fb54'),
    'pressure.png': ('image6.png','ad059d5fceca3822ddd9df0b4fd8d944a86bee09d503bdf1a722d3786c263824'),
}
RADIUS = F(3,2)


def pixels(name):
    original, digest = FILES[name]
    CACHE.mkdir(parents=True,exist_ok=True)
    path = CACHE/name
    if not path.exists():
        request = Request(SOURCE+'021_files/'+original,headers={
            'User-Agent':'Mozilla/5.0','Accept':'*/*','Referer':SOURCE+'021.html',
        })
        with urlopen(request,timeout=25) as response:
            payload = response.read(2_000_001)
        assert sha256(payload).hexdigest()==digest
        path.write_bytes(payload)
    assert sha256(path.read_bytes()).hexdigest()==digest
    return np.asarray(Image.open(path).convert('L'))


def masks():
    data = pixels('experimental-masks.png')
    return [tuple(i+1 for i,x in enumerate((140,184,228,271)) if data[y,x]<128)
            for y in (29,74,119,164,209,254)]


def read_pressures():
    data = pixels('pressure.png')
    assert data.shape==(309,549)
    ticks = np.flatnonzero((data[:245,100:114]<50).sum(axis=1)>=12)
    assert list(ticks)==[i for y in range(12,241,38) for i in (y,y+1)]
    zero = F(int(ticks[-1])+int(ticks[-2]),2)
    scale = F(3000,int(ticks[-2])-int(ticks[0]))
    centers = []
    for case,x in enumerate((143,216,289,362,435,508)):
        start = 100 if case<5 else 13  # avoid the legend on its covered columns
        filled = np.flatnonzero((data[start:230,x-1:x+2]<120).sum(axis=1)>=2)+start
        assert len(filled)>=7 and np.all(np.diff(filled[:6])==1)
        experiment = F(int(filled[0])+7)
        if case==5:
            # The separated filled diamond calibrates the common top-to-center offset.
            assert experiment==(F(int(filled[0]))+F(int(filled[14])))/2
        white_widths = {}
        for y in range(int(experiment)+1,min(int(experiment)+52,239)):
            row = data[y]
            if row[x-7:x-3].min()<100 and row[x+4:x+8].min()<100:
                white_widths[y] = max((w for w in range(8) if row[x-w:x+w+1].min()>180),default=-1)
        hollow = F(median([y for y,w in white_widths.items() if w==max(white_widths.values())]))
        assert hollow>experiment and max(white_widths.values())>=4
        centers.append(((zero-experiment)*scale,(zero-hollow)*scale))
    return centers, RADIUS*scale


def write(name, rows):
    with (HERE/f'fixed-flow-four-channel-{name}.csv').open('w') as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def number(x):
    return f'{float(x):.6f}'


def composed_pressure(p0, pa, pb, exponent):
    conductance = float(pa)**(-1/exponent)+float(pb)**(-1/exponent)-float(p0)**(-1/exponent)
    return conductance**(-exponent) if conductance>0 else None


def compare_unions(blockage,data,error):
    rows = []
    p0 = data[0][0]
    for a,b,target in ((1,2,3),(1,4,5)):
        assert not set(blockage[a])&set(blockage[b])
        assert set(blockage[a])|set(blockage[b])==set(blockage[target])
        pa,pb = data[a][0],data[b][0]
        measured,cfd = data[target]
        for n in (1,2):
            center = composed_pressure(p0,pa,pb,n)
            low = composed_pressure(p0+error,pa-error,pb-error,n)
            high = composed_pressure(p0-error,pa+error,pb+error,n)
            assert low is not None
            overlap = low<=measured+error and (high is None or high>=measured-error)
            rows.append(dict(case=target,calibration_cases=f'0 {a} {b}',exponent=n,
                             observed_mbar=number(measured),cfd_mbar=number(cfd),
                             predicted_mbar='' if center is None else number(center),
                             lower_mbar=number(low),upper_mbar='unbounded' if high is None else number(high),
                             relative_error='' if center is None else number(abs(center-measured)/measured),
                             raster_overlap=int(overlap)))
    write('unions',rows)


def replay():
    blockage = masks()
    assert [len(b) for b in blockage]==[0,1,1,2,2,3]
    assert len(set(blockage))==6
    data, error = read_pressures()
    open_pressure = data[0][0]
    rows = []
    all_intervals = {1:[],2:[]}
    for case,(blocked,(experiment,simulation)) in enumerate(zip(blockage,data,strict=True)):
        count = len(blocked)
        row = dict(case=case, plugged=' '.join(map(str,blocked)), count=count,
                   measured_mbar=number(experiment), cfd_mbar=number(simulation),
                   digitization_radius_mbar=number(error),
                   cfd_point_relative_error=number(abs(simulation-experiment)/experiment))
        for n in (1,2):
            factor = F(4,4-count)**n
            pure = open_pressure*factor
            row[f'pure_n{n}_mbar'] = number(pure)
            row[f'pure_n{n}_relative_error'] = number(abs(pure-experiment)/experiment)
            if case:
                lower = ((experiment-error)/(open_pressure+error)-1)/(factor-1)
                upper = ((experiment+error)/(open_pressure-error)-1)/(factor-1)
                all_intervals[n].append((lower,upper))
                row[f'n{n}_min_branch_share'] = number(lower)
                row[f'n{n}_max_branch_share'] = number(upper)
            else:
                row[f'n{n}_min_branch_share'] = row[f'n{n}_max_branch_share'] = ''
        rows.append(row)
    write('pressures',rows)

    groups = []
    for count in (1,2):
        low,high = sorted((data[i][0],i) for i,b in enumerate(blockage) if len(b)==count)
        p_low, low_case = low
        p_high, high_case = high
        accept, reject = p_low+error, p_high-error
        best = (p_high-p_low)/(p_high+p_low)
        robust = max(0,(reject-accept)/(reject+accept))
        groups.append(dict(count=count, lower_case=low_case, higher_case=high_case,
                           spread_mbar=number(p_high-p_low), minimax_relative_error=number(best),
                           raster_robust_relative_error=number(robust),
                           separating_cap_inclusive_mbar=number(accept) if accept<reject else '',
                           separating_cap_exclusive_mbar=number(reject) if accept<reject else ''))
    write('position',groups)
    compare_unions(blockage,data,error)
    for exponent, intervals in all_intervals.items():
        lower = max([a for a,_ in intervals]+[F(0)])
        upper = min([b for _,b in intervals]+[F(1)])
        print(f'n={exponent}, common nonnegative loss fraction: minimum {float(lower):.4f}, maximum {float(upper):.4f}')
        assert lower>upper
    for row in groups:
        print(row)


if __name__=='__main__':
    replay()
