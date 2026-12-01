"""Quantify the extra code words required by an uncertain absolute pressure scale."""
import csv
from fractions import Fraction
from time import process_time

from pressure_gap import HERE, read
from read_one import LIMIT
from regional_read_codes import GRID, Oscillation, compile_common

PERCENT = ('0','0.0022','0.005','0.01','0.02','0.03','0.0325')


def main():
    started = process_time()
    records = read('regional-code-envelopes.json.gz')['rows']
    table = []
    for percent in PERCENT:
        eta = Fraction(percent)/100
        bound = Oscillation(records,(1-eta)/(1+eta))
        at, (gap, label) = max(((j,bound.failing(j,j)) for j in range(GRID+1)),key=lambda p:p[1][0])
        entry = dict(half_width_percent=percent, exact_reply_lower=max(0,gap), exact_reply_index=at,
                     exact_reply_case='/'.join(map(str,label)))
        if gap>LIMIT:
            entry.update(min_codes='',max_codes='',six_bits='impossible at exact reply')
        else:
            lower = len(bound.pack())+1
            cuts = bound.cover()
            upper = len(cuts)-1 if cuts else None
            assert upper is None or lower<=upper
            verdict = ('sufficient' if upper is not None and upper<=64 else
                       'insufficient' if lower>64 else 'unclassified')
            entry.update(min_codes=lower,max_codes=upper,six_bits=verdict)
            if percent=='0.01' and verdict=='sufficient':
                compile_common(records,cuts,retention=bound.retention,filename='regional-calibrated-tables.bin')
        table.append(entry)
    with (HERE/'regional-code-calibration.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
    assert process_time()-started<=30
    print('7 scale settings, no new LPs or PDE solves')


if __name__=='__main__':
    main()
