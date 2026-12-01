"""Audit the last affine policy on digital records and both original nominal fields."""
import argparse
from fractions import Fraction as F
from math import floor

from absolute import shares,tail_costs
from affine_panel_check import parents
from compromise_verify import UNIT
import csv
import sys

from affine_frontier import OUT,inputs
from fixed_geometry import nominal_field
from grid_verify import exact_simplex
from pressure_gap import read
from read_one import LIMIT,state,condition,transport
from read_one_precision import native
from reply_unrounded import Independent,N,Plenum,cases,raw_state,real_shares


def failed_original():
    row,loc,ends,_,_=inputs()
    cert,locs=parents()['reservoir','Upper Ness','80']
    ref=locs['59']['refs']['0']
    sub=condition(row,loc,0)
    k=4
    x=(ref or cert)['individual'][k-1]['x']
    if ref is None:
        x=transport(x,loc,sub['mass'][loc[0]])
    lower=floor(UNIT*(tail_costs(ends[0])[k-1]-tail_costs(shares(sub,x))[k-1]))
    assert lower>LIMIT and read(OUT.name)['pending']
    print('discarded candidate, zero reply and fourth tail, lower units',lower,file=sys.stderr)


def main():
    failed_original()
    data=read('affine-frontier-refined.json.gz')
    if data['pending']:
        raise RuntimeError(f"{len(data['pending'])} slabs remain open")
    row,loc,_,_,_=inputs()
    q=row['mass'][loc[0]]
    x=data['endpoints']
    ends=[shares(condition(row,loc,s),v) for s,v in zip((0,q),x,strict=True)]
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['record','location','assembly','simplex_tails','upper_units','affine_suffices'])
    count,cap=exact_simplex(data['cells'],(row,loc,ends,None))
    writer.writerow([80,59,'digital',count,cap,int(cap<=LIMIT)])
    mat=next(m for p,_,i,m,*_ in cases() if (p,i)==('reservoir','80'))
    for name,engine in [('head',Independent(N)),('flow',Plenum())]:
        _,field=nominal_field(engine,mat)
        assert all(row[k]==state(field)[k] for k in ('background','mass'))
        raw=native(field,None)
        ends=[]
        for s,a in zip((0,q),x,strict=True):
            sub,_,m,b=raw_state(row,loc,s,*raw)
            ends.append(real_shares(sub,m,b,a))
        count,cap=exact_simplex(data['cells'],(row,loc,ends,raw))
        writer.writerow([80,59,name,count,cap,int(cap<=LIMIT)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--failed-original',action='store_true')
    if p.parse_args().failed_original:
        failed_original()
    else:
        main()
