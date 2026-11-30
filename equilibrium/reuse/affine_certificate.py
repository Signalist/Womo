"""Certify a linear-response witness under the physical link, with no nonlinear solver input."""
import gzip
import json
from math import isqrt
from fractions import Fraction as F

from compromise_verify import COLS, HERE, M, POINT, Q, UNIT, allocation, bound_record, ceil_div
from local import loads


def anchors(row, cert):
    x = allocation(cert['x'])
    d = x['denominator']*Q
    return [(2*POINT*v+d)//(2*d) for v in loads(row['mass'],row['background'],x)]


def secant(row):
    lows = row['background'].copy()
    highs = lows.copy()
    for q,cols in zip(row['mass'],COLS):
        for j in range(M):
            hits = [j in (c,c+1) for c in cols]
            lows[j] += q*all(hits)
            highs[j] += q*any(hits)
    a,b = 2*Q-min(lows),2*Q-max(highs)
    slope = F(2*Q**2,a*b)
    # max secant residual of h is 2Q/a+2Q/b-4Q/sqrt(a*b).
    # An upper square-root enclosure gives an outward upper residual.
    floor=isqrt(a*b*UNIT**2)
    root_hi=F(floor+int(floor*floor!=a*b*UNIT**2),UNIT)
    error=2*F(Q,a)+2*F(Q,b)-4*Q/root_hi
    assert error>=0
    return slope,error


def evaluate(row, rec):
    if rec['type']=='common':
        assert bound_record(row,dict(type='common'))[0]==[0,0]
        return [0,0],0
    if rec['type']=='fallback':
        return [0,UNIT],UNIT
    record=dict(type='optimized',individual=[dict(c,t=anchors(row,c)) for c in rec['individual']],
                joint=dict(rec['joint'],t=anchors(row,rec['joint'])))
    interval,_=bound_record(row,record)
    slope,error=secant(row)
    linlo,linhi=rec['linear']
    # All bounds use normalized units times UNIT.
    lower=slope*linlo-error*UNIT
    upper=slope*linhi+error*UNIT
    interval=[max(interval[0],lower.numerator//lower.denominator),
              min(interval[1],ceil_div(upper.numerator,upper.denominator))]
    assert 0<=interval[0]<=interval[1]
    # The upper bound is for this particular feasible witness, the lower for any witness.
    return interval,interval[1]-interval[0]


def main():
    rows=json.loads((HERE/'taper.json').read_text())['rows']
    with gzip.open(HERE/'compromise-affine.json.gz','rt') as stream:
        affine=json.load(stream)['rows']
    result=[]
    for row,rec in zip(rows,affine,strict=True):
        assert (row['rock'],row['i'])==(rec['rock'],rec['i'])
        bounds,excess=evaluate(row,rec)
        result.append(dict(rock=row['rock'],i=row['i'],bounds=bounds,suboptimality_upper=excess))
    (HERE/'affine-certificate.json').write_text(json.dumps(result,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
