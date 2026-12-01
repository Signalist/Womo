"""Verify a continuous same-region switch with exact five-branch pressure constraints."""
from fractions import Fraction as F
from itertools import combinations

COLUMNS = (0, 1, 2, 3, 5)


def hits(q, read, observed, b, x):
    residual = q-observed-b
    a, c = (observed,residual) if read == 0 else (residual,observed)
    masses = (a,b,c,x,1-q-x)
    return tuple(sum(m for i,m in zip(COLUMNS,masses,strict=True) if j in (i,i+1))
                 for j in range(max(COLUMNS)+2))


def projection(q, read, observed, cap):
    """Intersect the original blockage half-spaces and project their vertices."""
    zero = hits(q,read,observed,0,0)
    b_one = hits(q,read,observed,1,0)
    x_one = hits(q,read,observed,0,1)
    cons = [(b-z,x-z,cap-z) for z,b,x in zip(zero,b_one,x_one,strict=True)]
    cons.extend([(1,0,q-observed), (-1,0,0), (0,1,1-q), (0,-1,0)])
    points = []
    for (a,b,h),(c,d,k) in combinations(cons,2):
        det = a*d-b*c
        if det:
            candidate = (F(h*d-b*k,det), F(a*k-h*c,det))
            if all(u*candidate[0]+v*candidate[1]<=w for u,v,w in cons):
                points.append(candidate)
    return [(min(col),max(col)) for col in zip(*points,strict=True)]


def check(q):
    r = 1-q
    plateau = F(1,3)
    turn = q-plateau
    x0 = r-plateau

    # Segment endpoints suffice: each designed branch mass and expected peak
    # are affine between them, and the maximum over the original hits is convex.
    def local_peak(a):
        return max(q-a,a,plateau)

    def remote_peak(c):
        return max(q-c,c,(r+c)/2)

    for read, knots, peak, policy in (
        (0, (F(0),turn,plateau,q), local_peak, lambda a:(max(0,plateau-a),x0)),
        (2, (F(0),turn,r,q), remote_peak, lambda c:(0,max(0,(r-c)/2))),
    ):
        assert sorted(set(knots)) == list(knots)
        samples = sorted(set(knots) | {(u+v)/2 for u,v in zip(knots,knots[1:])})
        for observed in samples:
            b,x = policy(observed)
            assert 0<=b<=q-observed and 0<=x<=r
            assert max(hits(q,read,observed,b,x)) == peak(observed)
            assert projection(q,read,observed,peak(observed))

    # Compare the projected bounds at the two witness replies in each case.
    u = (q-plateau)/(q-turn)
    v = (q-r)/(q-turn)
    local_gap = u*x0/(1+2*u)
    remote_gap = v*x0/(1+v)
    assert min(local_gap,remote_gap)>0
    for fraction in (F(0),F(1,2),F(999,1000)):
        delta = fraction*local_gap
        b0,_ = projection(q,0,turn,local_peak(turn)+delta)
        b1,_ = projection(q,0,plateau,local_peak(plateau)+delta)
        assert u*b0[0]>b1[1]

        delta = fraction*remote_gap
        _,x1 = projection(q,2,turn,remote_peak(turn)+delta)
        _,x2 = projection(q,2,r,remote_peak(r)+delta)
        assert v*x1[0]>x2[1]
    return local_gap/2,remote_gap/2


def check_thresholds(q):
    r = 1-q
    def cdf(s):
        return 1-(1-s/q)**2

    thresholds = {F(i,24) for i in range(25)} | {r,q}
    for h in sorted(thresholds):
        cuts = {F(0),q,q-h,h,2*h-r,1-h,h-r}
        limits = sorted(c for c in cuts if 0<=c<=q)
        intervals = list(zip(limits,limits[1:]))
        rates = []
        for read in (0,2):
            def ambiguous(s):
                top = max(max(hits(q,read,s,b,x)) for b in (0,q-s) for x in (0,r))
                return top>h and bool(projection(q,read,s,h))

            for s in limits:
                if h<F(1,3) or h>=1:
                    predicted = False
                elif h<q:
                    high = h if read == 0 else min(h,2*h-r)
                    predicted = q-h<=s<=high
                else:
                    predicted = s<1-h if read == 0 else s>h-r
                assert ambiguous(s)==predicted
            rates.append(sum((cdf(v)-cdf(u) for u,v in intervals if ambiguous((u+v)/2)),F(0)))

        if h<F(1,3) or h>=1:
            expected = [0,0]
        elif h<q:
            expected = [cdf(h)-cdf(q-h),cdf(min(h,2*h-r))-cdf(q-h)]
        else:
            expected = [cdf(1-h),1-cdf(h-r)]
        assert rates==expected and rates[1]<=rates[0]
        if h==F(2,3):
            fixed = rates
    return fixed


def check_pressure_laws():
    q, beta = F(3,5),F(1,2)
    for read in (0,2):
        for j in range(17):
            reply = q*j/16
            b,x = (max(0,F(1,3)-reply),F(1,15)) if read==0 else (0,max(0,(1-q-reply)/2))
            observed = hits(q,read,reply,b,x)
            masses = (reply,b,q-reply-b,x,1-q-x) if read==0 else (q-reply-b,b,reply,x,1-q-x)
            for n in (1,2,3):
                direct = [sum(w*(1-beta if j in (i,i+1) else 1)
                              for i,w in zip(COLUMNS,masses,strict=True))**(-n)
                          for j in range(max(COLUMNS)+2)]
                assert direct==[(1-beta*h)**(-n) for h in observed]
                assert max(direct)==(1-beta*max(observed))**(-n)
                for hit in observed:
                    for gap in (F(4,195),F(1,40)):
                        if hit+gap<=1:
                            assert (1-beta*(hit+gap))**(-n)-(1-beta*hit)**(-n)>=n*beta*gap
    print('The switch survives a common quadratic loss with lower bounds 4/195 and 1/40 of nominal.')


def nominal_state(q,a,c,x):
    shares = (a,q-a-c,c,x,1-q-x)
    assert min(shares)>=0
    return shares


def maximum_hit(state):
    return max(sum(value for col,value in zip(COLUMNS,state,strict=True) if j in (col,col+1))
               for j in range(max(COLUMNS)+2))


def compatible_corners(state, read):
    """Enumerate extremes on the two residual simplexes after exact branch observations."""
    corners = [state]
    for group in ((0,1,2),(3,4)):
        free = [i for i in group if i not in read]
        if not free:
            continue
        remaining = sum(state[i] for i in free)
        split = []
        for point in corners:
            for i in free:
                split.append(tuple(value if j not in free else remaining if j==i else F(0)
                                   for j,value in enumerate(point)))
        corners = split
    return corners


def adaptive_witness(q,h):
    r = 1-q
    if h<q:
        if h==F(1,3):
            c = q-h
        else:
            lower,upper = max(q-h,h-r),min(h,2*h-r)
            assert lower<upper
            c = (lower+upper)/2
        a = q-h
    else:
        c = (h-r+q)/2
        a = (q-c)/2
    return nominal_state(q,a,c,h-c)


def check_adaptive_budget(q):
    r = 1-q
    queries = range(5)
    thresholds = {F(j,48) for j in range(49)} | {q,r,1-r/2,1-F(1,4096)}
    for h in sorted(thresholds):
        if h<F(1,3) or h>=1:
            continue
        state = adaptive_witness(q,h)
        assert maximum_hit(state)==h
        worst_reads = 3 if h<q else 2
        for prefix in combinations(queries,worst_reads-1):
            assert any(maximum_hit(v)>h for v in compatible_corners(state,prefix))
        if h>=q:
            for first in (0,1):
                for second in set(queries)-{first}:
                    prefix = (first,second)
                    assert any(maximum_hit(v)>h for v in compatible_corners(state,prefix))

    # Directly check the high-threshold partitions against the original footprints.
    for j in range(5):
        c = q*j/4
        for k in range(5-j):
            a = q*k/4
            for l in range(5):
                x = r*l/4
                state = nominal_state(q,a,c,x)
                one = [max(maximum_hit(v) for v in compatible_corners(state,(i,))) for i in queries]
                both = compatible_corners(state,(2,3))
                for h in (q,(q+1)/2,F(1)):
                    predicted = (a<1-h,state[1]<1-h,c>h-r,x>h-q,x>h-q)
                    assert tuple(v>h for v in one)==predicted
                    assert all((maximum_hit(v)<=h)==(c+x<=h) for v in both)
                    assert not predicted[2] or predicted[0] and predicted[1]


def compare_split_laws():
    q,h = F(3,5),F(2,3)
    r = 1-q
    c_cut = h-r
    x_cut = h-q
    # Independently integrate the length of the nominal first-region split
    # at the observed c. The density is proportional to q-c.
    first_area = ((q-c_cut)**2)/2
    c_tail = first_area/(q*q/2)
    reference = (r-x_cut)/r
    mixed = reference/4  # the concentrated component ends below x_cut
    assert x_cut>F(1,30)
    assert (c_tail,reference,mixed)==(F(25,81),F(5,6),F(5,24))
    assert mixed<c_tail<reference
    print(f'At hit cap 2/3 expected reads are {1+c_tail} starting at c and '
          f'{1+reference} starting remotely. A full-support remote mixture '
          f'changes the remote expected read count to {1+mixed}.')


def main():
    local,remote = check(F(3,5))
    assert (local,remote) == (F(2,195),F(1,80))
    assert min(local,remote)>F(6522,10**7)
    for j in range(13,24):
        check(F(1,2)+F(j,144))
    print(f'Exact pressure-loss lower bounds: local {local}, remote {remote} of nominal.')
    print('Read 0 needs only the queried region to bend; read 2 needs only the other region.')
    check_pressure_laws()
    a,c = check_thresholds(F(3,5))
    assert (a,c)==(F(65,81),F(25,81))
    for q in (F(7,12),F(5,8)):
        check_thresholds(q)
    print(f'At 1.5 times nominal pressure the exact ambiguity falls from {a} to {c}.')
    for q in (F(13,24),F(7,12),F(3,5),F(5,8),F(2,3)-F(1,96)):
        check_adaptive_budget(q)
    compare_split_laws()
    print('Checked all shorter read sets at the two and three read boundaries.')


if __name__ == '__main__':
    main()
