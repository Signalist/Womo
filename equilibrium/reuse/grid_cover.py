"""Continuous reply covers based on objective-value bounds and public moduli."""
from fractions import Fraction as F
from itertools import accumulate

from absolute import shares
from before_read import prefixes
from compromise_verify import Q, UNIT, ceil_div
from continuum import concave_slopes
from local import COLS, M
from read_one import LIMIT

BETA_STEPS = 128
HIT_SCALE = 2**40


def hit_range(row):
    low = row['background'].copy()
    high = low.copy()
    for mass, cols in zip(row['mass'], COLS, strict=True):
        for j in range(M):
            hits = [col <= j <= col+1 for col in cols]
            low[j] += mass * all(hits)
            high[j] += mass * any(hits)
    assert max(high) < Q
    return low, high


def moduli(row, query):
    """Ceilings, in UNIT pressure per unit normalized reply and strength."""
    low, high = hit_range(row)
    group, chosen = query
    footprint = {chosen, chosen+1}
    directions = [(footprint-{c,c+1}, {c,c+1}-footprint) for c in COLS[group] if c != chosen]
    slope = [F(Q**2, (Q-u)**2) for u in high]
    kth = sorted(low, reverse=True)
    top_derivative = sorted((F(u*Q,(Q-u)**2) for u in high), reverse=True)
    reply = []
    strength = []
    for k in range(1,M+1):
        def price(indices):
            available = sorted((slope[j] for j in indices if high[j]>=kth[k-1]), reverse=True)
            return sum(available[:k],F(0))/k
        pos = max(price(inc) for inc,_ in directions)
        neg = max(price(dec) for _,dec in directions)
        reply.append(ceil_units(pos+neg))
        # Each fixed feasible allocation has its derivative between these two ordered means.
        strength.append(ceil_units((sum(top_derivative[:k])-F(sum(kth[:k]),Q))/k))
    return reply,strength


def ceil_units(value):
    value = F(value)
    return ceil_div(UNIT*value.numerator,value.denominator)


def rounded_hits(values, upper):
    def integer(v):
        numerator = v.numerator*HIT_SCALE
        return ceil_div(numerator,v.denominator) if upper else numerator//v.denominator
    out = sorted(map(integer,values),reverse=True)
    assert 0<=out[-1]<=out[0]<HIT_SCALE
    return out


def gaps(upper, lower, numerator, denominator):
    """Tail-by-tail upper on the witness minus a weak-majorization floor."""
    d = denominator*HIT_SCALE
    increments = (ceil_div(UNIT*numerator*y,d-numerator*y) -
                  UNIT*numerator*v//(d-numerator*v) for y,v in zip(upper,lower,strict=True))
    return [ceil_div(s,k) for k,s in enumerate(accumulate(increments),1)]


def knot_values(row,x,individual):
    upper = rounded_hits(shares(row,x),True)
    lower = rounded_hits(concave_slopes(prefixes(row,individual)),False)
    return upper,lower


def grid_cap(upper,lower,bd):
    # With only pointwise strength information, two adjacent cones give a tent.
    # If even a zero bracket at every knot cannot pass, avoid unnecessary evaluations.
    if max(bd)>2*BETA_STEPS*LIMIT:
        return None
    cap = [0]*M
    left = [0]*M
    for j in range(1,BETA_STEPS+1):
        right = gaps(upper,lower,j,BETA_STEPS)
        for i,(a,b,slope) in enumerate(zip(left,right,bd,strict=True)):
            cap[i] = max(cap[i],min(min(a,b)+ceil_div(slope,BETA_STEPS),
                                   ceil_div((a+b)*BETA_STEPS+slope,2*BETA_STEPS)))
        left = right
    return cap


def radius(caps, reply, mass):
    if caps is None or max(caps)>LIMIT:
        return None
    # Reply is recorded in Q integer units; the covered interval is real.
    distances = [F((LIMIT-v)*Q,d) for d,v in zip(reply,caps,strict=True) if d]
    return min([F(mass),*distances])


def coverage(points,mass):
    end = F(0)
    for a,b in sorted(points):
        if a>end:
            return False
        end=max(b,end)
        if end>=mass:
            return True
    return False


def strength_free_floor(mass,reply):
    """Necessary number even for a value-only cone checker given zero tail losses."""
    return ceil_div(mass*max(reply),2*Q*LIMIT)
