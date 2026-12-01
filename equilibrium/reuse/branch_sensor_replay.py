"""Replay the two gravimetric water-flow vectors of Kandlikar et al."""
import csv
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import re
from subprocess import check_output
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1]/'.cache'/'branch-flow'
SHA = '98d66dfe96ac60d9623e9a744eb82a88a970f2f15a7146cd8d93dd9aab835bb3'
PDF = ('https://citeseerx.ist.psu.edu/document?doi=47772e3115b3475f648104679d43aec6efe6de9e'
       '&repid=rep1&type=pdf')


def official_copy():
    CACHE.mkdir(parents=True,exist_ok=True)
    path = CACHE/'kandlikar.pdf'
    if not path.exists():
        request = Request(PDF,headers={'User-Agent':'Mozilla/5.0','Accept':'*/*'})
        with urlopen(request,timeout=30) as response:
            content = response.read(4_000_001)
        assert sha256(content).hexdigest()==SHA
        path.write_bytes(content)
    assert sha256(path.read_bytes()).hexdigest()==SHA
    return path


def table(text,start,stop):
    content = text.split(start,1)[1].split(stop,1)[0]
    number = r'(\d+\.\d{3})'
    separators = r'\s+'+r'\s+'.join([number]*4)
    rows = re.findall(r'^\s*Tube\s+([1-4])'+separators+r'\s*$',content,re.M)
    totals = re.findall(r'^\s*Total'+separators+r'\s*$',content,re.M)
    assert [row[0] for row in rows]==list('1234') and len(totals)==1
    measured,predicted,difference,_ = list(zip(*(list(map(F,row[1:])) for row in rows),strict=True))
    for given, derived in zip(map(F,totals[0][:2]),(sum(measured),sum(predicted)),strict=True):
        assert abs(given-derived)<=F(1,500)
    for m,p,d in zip(measured,predicted,difference,strict=True):
        assert abs(abs(m-p)-d)<=F(1,500)
    return measured,predicted


def normal(values):
    total = sum(values)
    return [v/total for v in values]


def replay(text):
    compact = ' '.join(text.split())
    assert '82.5 mm length' in compact and '0.54 mm inner diameters' in compact
    assert '23 mm extension on tube 2' in compact and '50 mL/min' in compact
    start,start_proxy = table(text,'Summary of case 1.A','Table 4')
    hold,hold_proxy = table(text,'Summary of case 1.2','ures to represent')
    reference, target = normal(start),normal(hold)
    source, source_hold = normal(start_proxy),normal(hold_proxy)

    k = F(825,1055)
    a,b,c,d = reference
    length = normal((a,k*b,c,d))

    # The flow odds eliminate total pressure and all unchanged conductances.
    observed_factor = (target[1]/(1-target[1]))/(b/(1-b))
    unchanged_before = normal([start[j] for j in (0,2,3)])
    unchanged_after = normal([hold[j] for j in (0,2,3)])
    max_unchanged = max(abs(x-y) for x,y in zip(unchanged_before,unchanged_after,strict=True))
    assert max_unchanged<F(1,250)

    rows = []
    for j in range(4):
        row = dict(tube=j+1, reference_weighed_ml_min=start[j], target_weighed_ml_min=hold[j],
                   reference_pressure_est_ml_min=start_proxy[j], target_pressure_est_ml_min=hold_proxy[j],
                   reference_share=reference[j], target_share=target[j],
                   reference_pressure_share=source[j], target_pressure_share=source_hold[j],
                   unchanged_share_forecast=reference[j], ideal_length_forecast=length[j])
        rows.append({key: value if key=='tube' else f'{float(value):.9f}' for key,value in row.items()})
    with (HERE/'branch-sensor-replay.csv').open('w') as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

    group = a+b
    predicted_unread_upper = k*group/(1-(1-k)*group)
    assert target[1]<predicted_unread_upper
    reference_error = max(abs(x-y) for x,y in zip(source,reference,strict=True))
    held_error = max(abs(x-y) for x,y in zip(source_hold,target,strict=True))
    print(f'Gravimetric totals: {float(sum(start)):.3f}, {float(sum(hold)):.3f} mL/min.')
    print(f'Tube 2: measured {float(100*target[1]):.3f}%, length-only {float(100*length[1]):.3f}%, '
          f'unchanged {float(100*b):.3f}%, pressure-proxy {float(100*source_hold[1]):.3f}%.')
    print(f'Ideal multiplier {float(k):.6f}, effective paired multiplier {float(observed_factor):.6f}.')
    print(f'Maximum redistribution among unchanged tubes {float(100*max_unchanged):.3f} '
          'percentage points, normalizing within their subgroup.')
    print(f'Maximum pressure-proxy share discrepancies: {100*float(reference_error):.3f} and '
          f'{100*float(held_error):.3f} percentage points.')


if __name__=='__main__':
    content = check_output(['pdftotext','-layout',official_copy(),'-'],encoding='utf-8')
    replay(content)
