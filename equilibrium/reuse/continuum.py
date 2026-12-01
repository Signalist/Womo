"""A common lower load profile and a single allocation certify all reciprocal contrasts."""
import gzip
import json
from fractions import Fraction as F
from itertools import accumulate

from compromise_verify import HERE, M, Q, UNIT, WEIGHT, allocation, ceil_div, weights
from local import loads, support, validate

BETAS = (F(1, 2), F(9, 10), F(1))


def concave_slopes(prefix):
    """Slopes of the least concave majorant of nondecreasing prefix lower bounds."""
    blocks = []
    last = 0
    for value in prefix:
        value = max(last, value)
        blocks.append((value-last, 1))
        last = value
        while len(blocks) > 1:
            a,n = blocks[-2]
            b,m = blocks[-1]
            if a*m >= b*n:
                break
            blocks[-2:] = [(a+b,n+m)]
    return [F(a,n) for a,n in blocks for _ in range(n)]


def curve(loads_sorted, beta):
    return list(accumulate(1/(1-beta*v) for v in loads_sorted))


def ceil_units(value):
    return ceil_div(UNIT*value.numerator, value.denominator)


def raw_prefixes(row, affine):
    return [F(support(row['mass'],row['background'],weights(c['z'],k)),WEIGHT*Q)
            for k,c in enumerate(affine['individual'],1)]


def deployment_scalars(row, affine):
    """Standalone peak and linear deficit; requires no concave hull or nonlinear benchmark."""
    if affine['type']=='common':
        cert=row['arms']['full']
        assert cert['decision']=='yes' and validate(row['mass'],row['background'],cert)
        chosen=cert['allocation']
    else:
        chosen=allocation(affine['joint']['x'])
    y=sorted(loads(row['mass'],row['background'],chosen),reverse=True)
    denominator=Q*chosen['denominator']
    peak=F(y[0],denominator)
    if affine['type']=='common':
        return peak,F(0)
    bounds=raw_prefixes(row,affine)
    assert len(bounds)==len(y)==M
    return peak,max((F(s,denominator)-b)/k for k,(s,b) in enumerate(zip(accumulate(y),bounds),1))


def profiles(row, affine):
    m,b = row['mass'],row['background']
    if affine['type'] == 'common':
        common = row['arms']['full']
        assert validate(m,b,common) and common['decision']=='yes'
        assignment = common['allocation']
    else:
        assert affine['type']=='affine'
        assignment = allocation(affine['joint']['x'])
    y = sorted([F(v,Q*assignment['denominator']) for v in loads(m,b,assignment)],reverse=True)
    if affine['type']=='common':
        return y,y
    prefix = raw_prefixes(row,affine)
    v = concave_slopes(prefix)
    assert len(v)==len(y)==M and 0<=v[-1]<=v[0]<=y[0]<=1
    assert all(a<=s<=t for a,s,t in zip(prefix,accumulate(v),accumulate(y),strict=True))
    # Each straight segment joins two certified lower prefixes. Concavity of the
    # true prefix minima puts every interpolated value below the true minimum.
    total=F(0)
    floor=F(0)
    for j,slope in enumerate(v):
        floor=max(floor,prefix[j])
        total+=slope
        if j==M-1 or slope!=v[j+1]:
            assert total==floor
    return y,v


def scalar_cap(peak, deficit, beta):
    effective = min(peak,deficit)
    return beta*effective/((1-beta*peak)*(1-beta*(peak-effective)))


def summarize(row, affine):
    y,v = profiles(row,affine)
    raw = max((a-b)/k for k,(a,b) in enumerate(zip(accumulate(y),accumulate(v)),1))
    caps = {}
    for beta in BETAS:
        if beta*y[0] >= 1:
            caps[str(beta)] = None
            continue
        first,second = curve(y,beta),curve(v,beta)
        differences = [(a-b)/k for k,(a,b) in enumerate(zip(first,second),1)]
        assert min(differences)>=0
        price = max(differences)
        scalar = scalar_cap(y[0],raw,beta)
        assert price <= scalar
        caps[str(beta)] = dict(profile=ceil_units(price),shift=ceil_units(scalar),
                               critical_k=differences.index(price)+1)
    return dict(raw_upper=ceil_units(raw),load=[str(t) for t in y],
                lower_profile=[str(t) for t in v],caps=caps)


def development():
    rows=json.loads((HERE/'taper.json').read_text())['rows']
    with gzip.open(HERE/'compromise-affine.json.gz','rt') as f:
        affines=json.load(f)['rows']
    with gzip.open(HERE/'compromise.json.gz','rt') as f:
        optimal=json.load(f)['rows']
    data=[]
    for r,a,o in zip(rows,affines,optimal,strict=True):
        assert (r['rock'],r['i'])==(a['rock'],a['i'])==(o['rock'],o['i'])
        result=summarize(r,a)
        assert result['caps']['1/2']['profile']>=a['physical'][0]
        assert result['raw_upper']<=a['linear'][1] and result['raw_upper']>=a['linear'][0]
        # Compare all 33 physical lower bounds with the independent individual feasible upper bounds.
        prefix=curve(list(map(F,result['lower_profile'])),F(1,2))
        assert all(s/k-1<=F(u,UNIT) for k,(s,(_,u)) in enumerate(zip(prefix,o['tail_bounds']),1))
        data.append(dict(rock=r['rock'],i=r['i'],**result))
    (HERE/'continuum-ct.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
    print('CT panel',len(data),'max caps (% nominal)',
          [max(r['caps'][str(beta)]['profile'] for r in data)/1e10 for beta in BETAS])


if __name__=='__main__':
    development()
