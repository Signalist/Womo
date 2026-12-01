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
    assert points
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
            projection(q,read,observed,peak(observed))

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


def main():
    local,remote = check(F(3,5))
    assert (local,remote) == (F(2,195),F(1,80))
    assert min(local,remote)>F(6522,10**7)
    for j in range(13,24):
        check(F(1,2)+F(j,144))
    print(f'Exact pressure-loss lower bounds: local {local}, remote {remote} of nominal.')
    print('Read 0 needs only the queried region to bend; read 2 needs only the other region.')


if __name__ == '__main__':
    main()
