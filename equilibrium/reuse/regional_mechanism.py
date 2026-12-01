"""Reduce the two aquifer lower witnesses to an explicit two-reply price conflict."""
import csv
from fractions import Fraction as F
from math import floor
import sys

from affine_transfer import cases
from compromise_verify import UNIT
from pressure_gap import read
from read_one import MENU
from regional_price import Price, challengers
from regional_study import assemblies
from regional_verify import lower


def main():
    samples=read('regional-aquifer.json.gz')['rows']
    key=tuple(samples[0]['case'])
    row=next(r for *i,r in cases() if tuple(i)==key)
    raw=assemblies(key,row)
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['read_column','necessary_region','assembly','second_reply_fraction','first_penalized_columns',
                'second_penalized_columns','first_unit_price','second_unit_price','original_regional_mass',
                'unrestricted_plane_sum_percent','affine_penalty_percent','lower_units'])
    for item in samples:
        key=tuple(item['case'])
        loc=MENU[key[-1]]
        g=item['group']
        cts=challengers(key)
        for name,record in raw.items():
            p=Price(row,loc,cts,record)
            zero,v=sorted(p.slopes)
            assert zero==0 and 0<v<1
            columns=p.cols[g]
            prices=[{c:p.slopes[t][c]+p.slopes[t][c+1] for c in columns} for t in (zero,v)]
            groups=[{c for c,cost in pr.items() if cost} for pr in prices]
            assert groups[0].isdisjoint(groups[1]) and groups[0]|groups[1]==set(columns)
            u,a=[next(iter(set(pr[c] for c in group))) for pr,group in zip(prices,groups,strict=True)]
            assert all(set(pr[c] for c in group)=={val} for pr,group,val in zip(prices,groups,(u,a),strict=True))
            base=p.off+sum(p.cost(j,'fixed',cols) for j,cols in enumerate(p.cols))
            penalty=p.mass[g]*min(u,(1-v)*a)
            assert penalty==p.cost(g,'affine')-p.cost(g,'fixed',columns)
            certified=floor(UNIT*(base+penalty))
            assert certified==item['lower']['shared'][name]==lower(row,loc,cts,record,g,'affine')
            w.writerow([loc[1],g,name,str(v),*[' '.join(map(str,sorted(cs))) for cs in groups],
                        str(u),str(a),str(p.mass[g]),float(100*base),float(100*penalty),certified])


if __name__=='__main__':
    main()
