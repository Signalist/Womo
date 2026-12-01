"""Verify the three-blockage pressure separation using exact rational arithmetic."""
from fractions import Fraction as F
from itertools import pairwise


def hits(t, z):
    return sorted((t+z, 3-t-z, t+F(1,2)), reverse=True)


def clipped(t):
    return min(F(1), max(F(0), F(3,2)-t))


def verify():
    knots = list(map(F, (0, '1/2', 1, '3/2', 2)))
    policies = [lambda t: 1-t/3, lambda t: (2-t)/3]
    loss = []
    for k, policy in enumerate(policies, 1):
        errors = []
        for t in knots:
            assert 0 <= policy(t) <= 1
            errors.append((sum(hits(t, policy(t))[:k])-sum(hits(t, clipped(t))[:k]))/k)
        loss.append(max(errors))
    # On each interval the oracle allocation is affine and the order of its
    # three hit shares is fixed. Thus the oracle's linear tail is affine;
    # the candidate's ordered sum is convex and has its maximum gap at an end.
    def coordinates(t):
        z = clipped(t)
        return t+z, 3-t-z, t+F(1,2)
    for a, b in pairwise(knots):
        assert 2*clipped((a+b)/2) == clipped(a)+clipped(b)
        left, right = coordinates(a), coordinates(b)
        for i in range(3):
            for j in range(i):
                assert (left[i]-left[j])*(right[i]-right[j]) >= 0
    assert loss == [F(1,6), F(1,12)]
    # The two defeating replies evaluate affine z at t=1/2 and t=3/2.
    # Their weighted regret lower is affine in the free endpoint values a,b.
    for a in (0, 1):
        for b in (0, 1):
            first = 1-F(3*a+b, 4)
            second = F(a+3*b, 8)
            assert F(3,5)*first+F(2,5)*second == F(3-2*a, 5) >= F(1,5)
    u = F(1,280)
    largest = u*loss[0]/(1-3*u)**2
    two_mean = u*loss[1]+9*u*u/(1-3*u)
    common = u/5
    threshold = F(6522, 10**7)
    assert max(largest, two_mean) < threshold < common
    return largest, two_mean, common


if __name__ == '__main__':
    for label, value in zip(('largest upper', 'two-mean upper', 'shared lower'), verify(), strict=True):
        print(label, value, f'{100*float(value):.8f}% nominal')
