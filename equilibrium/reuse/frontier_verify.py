"""Audit the last affine policy on digital records and both original nominal fields."""
from fractions import Fraction as F
import csv
import sys

from affine_frontier import OUT,inputs
from fixed_geometry import nominal_field
from grid_verify import exact_simplex
from pressure_gap import read
from read_one import LIMIT,state
from read_one_precision import native
from reply_unrounded import Independent,N,Plenum,cases,raw_state,real_shares


def main():
    data=read(OUT.name)
    if data['pending']:
        raise RuntimeError(f"{len(data['pending'])} slabs remain open")
    row,loc,ends,_,x=inputs()
    q=row['mass'][loc[0]]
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
    main()
