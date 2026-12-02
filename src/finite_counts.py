"""One-sided hypergeometric upper limits for finite binary populations."""
from fractions import Fraction
from math import comb, isclose

from scipy.stats import hypergeom


def first_true(low, high, predicate):
    while low < high:
        mid = (low + high)//2
        if predicate(mid):
            high = mid
        else:
            low = mid + 1
    return low


def upper_total(size, paid, hits, tail=.025):
    if not paid:
        return size

    def excluded(total):
        cdf = hypergeom.cdf(hits, size, total, paid)
        if not isclose(cdf, float(tail), rel_tol=1e-10, abs_tol=0.):
            return cdf <= float(tail)
        # Resolve borderline endpoints with integer arithmetic at the supplied level.
        level = Fraction(tail)
        lo,hi = max(0,paid+total-size),min(hits,total,paid)
        count = sum(comb(total,j)*comb(size-total,paid-j) for j in range(lo,hi+1))
        return count*level.denominator <= comb(size,paid)*level.numerator

    return first_true(hits, size-paid+hits+1, excluded)-1
