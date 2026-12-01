"""Check all-branch indistinguishability and exact fallback probabilities."""
import csv
from fractions import Fraction as F
from pathlib import Path

from regional_parallel_switch import maximum_hit, nominal_state


HERE = Path(__file__).resolve().parent
RADII = (F(0),F(1,400),F(1,200),F(1,100),F(1,50))


def clipped(value, cap):
    return max(0,min(cap,value))


def compatible_hit_bounds(c,x,q,error):
    r = 1-q
    e = 2*error
    return clipped(c-e,q)+clipped(x-e,r),clipped(c+e,q)+clipped(x+e,r)


def move(state,c,x,q):
    """Change c and x while distributing the c change among a and b."""
    delta = c-state[2]
    a = max(0,state[0]-delta)
    return nominal_state(q,a,c,x)


def verify_overlap(q,h,d):
    r = 1-q
    samples = [F(i,8) for i in range(9)]
    # Includes the interior threshold and extreme allocations of both regions.
    points = [(q*ac,q*c,r*x) for c in samples for ac in samples for x in samples if ac+c<=1]
    c = (h-r+q)/2
    points.append(((q-c)/2,c,h-c))
    witnessed_both = False
    for a,c,x in points:
        truth = nominal_state(q,a,c,x)
        exact = maximum_hit(truth)<=h
        assert exact==(c+x<=h)
        low,high = compatible_hit_bounds(c,x,q,d)
        hit_extremes = []
        for sign in (-1,1):
            other = move(truth,clipped(c+sign*2*d,q),clipped(x+sign*2*d,r),q)
            shared = tuple((first+second)/2 for first,second in zip(truth,other,strict=True))
            for state in (truth,other):
                assert all(abs(m-t)<=d for m,t in zip(shared,state,strict=True))
            hit = other[2]+other[3]
            hit_extremes.append(hit)
            assert (maximum_hit(other)<=h)==(hit<=h)
            assert sum(shared[:3])==q and sum(shared[3:])==r
        assert hit_extremes==[low,high]
        witnessed_both |= low<=h<high
    assert witnessed_both==bool(d)


def certified_probability(q,h,d):
    """Integrate over the true local simplex and independent uniform remote split."""
    r = 1-q
    e = 2*d
    knots = sorted({p for p in (0,q,e,q-e,h-r-e,h-2*e,h-r+2*e) if 0<=p<=q})

    def lengths(c):
        remaining = h-min(q,c+e)
        accept = r if remaining>=r else clipped(remaining-e,r)
        reject = clipped(r-h+max(0,c-e)-e,r)
        density = 2*(q-c)/(q*q*r)
        return density*accept,density*reject

    masses = [F(0),F(0)]
    for left,right in zip(knots,knots[1:]):
        width = right-left
        # Interior rule integrates a quadratic exactly even at jumps between segments.
        samples = [lengths(left+width*j/4) for j in (1,2,3)]
        for k,(first,middle,last) in enumerate(zip(*samples,strict=True)):
            masses[k] += width*(2*first-middle+2*last)/3
    assert all(0<=p<=1 for p in masses) and sum(masses)<=1
    return masses


def main():
    q,h=F(3,5),F(2,3)
    r=1-q
    rows = []
    last = F(0)
    for radius in RADII:
        verify_overlap(q,h,radius)
        accept,reject = certified_probability(q,h,radius)
        fallback = 1-accept-reject
        local = 1+(1-clipped(h-r-2*radius,q)/q)**2
        remote = 2-clipped(h-q-2*radius,r)/r
        assert fallback>=last and local<remote
        last = fallback
        if not radius:
            assert (fallback,local,remote)==(0,F(106,81),F(11,6))
        rows.append(dict(radius=str(radius),worst_fallback=str(fallback),
                         fallback_pct=f'{100*float(fallback):.8f}',
                         local_first_reads=f'{float(local):.8f}',remote_first_reads=f'{float(remote):.8f}',
                         local_break_even_pressure_cost=f'{float(local/(1-fallback)):.8f}',
                         remote_break_even_pressure_cost=f'{float(remote/(1-fallback)):.8f}',
                         guaranteed_accept_pct=f'{100*float(accept):.8f}',
                         guaranteed_reject_pct=f'{100*float(reject):.8f}'))
    with (HERE/'noisy-branch-decisions.csv').open('w') as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Verified all-coordinate overlapping reports for both extrema.')
    for row in rows:
        print(row)


if __name__=='__main__':
    main()
