"""Exact parallel conductance checks for the sharp three-reply example."""
from fractions import Fraction as F
from itertools import combinations

m, r = F(1,3), F(2,3)


def optimum(t):
    return (r-m*max(t,1-t))/2


def pressure(t,x):
    branches = {0:m*t, 1:x, 2:m*(1-t), 4:r-x}
    assert min(branches.values())>=0 and sum(branches.values())==1
    conductances = [sum(amount*(F(1,2) if j in (i,i+1) else 1)
                        for i,amount in branches.items()) for j in range(6)]
    return 1/min(conductances)


def allowed(t,tolerance):
    p = pressure(t,optimum(t))+tolerance
    max_hit = 2*(1-1/p)
    return max(0,r-max_hit),min(r,max_hit-m*max(t,1-t))


def main():
    grid = [F(j,32) for j in range(33)]
    for u,v in combinations(grid,2):
        slope = (optimum(v)-optimum(u))/(v-u)
        intercept = optimum(u)-slope*u
        assert 0<=intercept<=r and 0<=intercept+slope<=r
        for t in (u,v):
            x = intercept+slope*t
            assert allowed(t,0)==(x,x)
    for tol in (F(6522,10000000), F(1,48)):
        middle = allowed(F(1,2),tol)
        ends = [allowed(t,tol) for t in (0,1)]
        assert middle[0]>(ends[0][1]+ends[1][1])/2
    print('528 feasible exact secants; 3-reply exclusion above 1/48 of nominal pressure')


if __name__=='__main__':
    main()
