"""Recompute the sharp distribution-shift radius for the pressure-read ranking."""
import csv
from decimal import Decimal
from fractions import Fraction as F
from itertools import product
from math import ceil, floor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from regional_noisy_objectives import H, Q, R, RADII, conditional_bounds, rates

GRID = (16, 32, 64)



def output_bound(value, direction):
    units = 10**14
    return f'{Decimal(direction(value*units))/Decimal(units):.14f}'


def check_lift(u, v, cutoff, offset, radius):
    def lift(c, x):
        return ((Q-c)/3, 2*(Q-c)/3, c, x, R-x)

    for c, x in product((F(0),u-cutoff/2,u,Q), (F(0),v,v+cutoff/2,R)):
        c_dest = u+offset if u-cutoff <= c <= u else c
        x_dest = v if v < x <= v+cutoff else x
        old, new = lift(c,x), lift(c_dest,x_dest)
        assert min(*old,*new) >= 0 and sum(old) == sum(new) == 1
        assert sum(old[:3]) == sum(new[:3]) == Q
        assert sum(abs(a-b) for a,b in zip(old,new,strict=True))/2 == abs(c_dest-c)+abs(x_dest-x)
        for read, original, transported, edge in ((2,c,c_dest,u), (3,x,x_dest,v)):
            assert (H < conditional_bounds(read, original, 2*radius)[1]) == (original > edge)
            assert (H < conditional_bounds(read, transported, 2*radius)[1]) == (transported > edge)



def bracket_increasing(fn, value, upper):
    lo, hi = F(0), upper
    assert fn(lo) < value < fn(hi)
    for _ in range(48):
        mid = (lo+hi)/2
        if fn(mid) < value:
            lo = mid
        else:
            hi = mid
    assert fn(lo) < value <= fn(hi)
    return lo, hi


def cutoff_and_cost(u, v, gap, radius):
    def c_mass(t):
        return (2*(Q-u)*t+t*t)/(Q*Q)

    def mass(t):
        return c_mass(t)+t/R

    def cost(t):
        return ((Q-u)/(Q*Q)+1/(2*R))*t*t+2*t**3/(3*Q*Q)

    lo, hi = bracket_increasing(mass, gap, min(u,R-v))
    _, shift_cutoff = bracket_increasing(cost, F(1,100), lo)
    gap_bound = gap-mass(shift_cutoff)
    assert gap_bound > 0
    # Push the local mass strictly across its open event boundary and overshoot the tie.
    witness_t = hi+F(1,10**6)
    positive_offset = F(1,10**7)
    assert witness_t < min(u,R-v) and u+positive_offset < Q
    flipped_gap = gap-mass(witness_t)
    assert flipped_gap < 0
    check_lift(u,v,witness_t,positive_offset,radius)
    witness_cost = cost(witness_t)+positive_offset*c_mass(witness_t)
    return lo, hi, cost(lo), cost(hi), witness_cost, flipped_gap, gap_bound


def independent_grid(u, v, count):
    """Allow each discrete source to move to the nearest point of any target quadrant."""
    cell = np.arange(count)
    c = (cell+.5)*float(Q)/count
    x = (cell+.5)*float(R)/count
    local_mass = ((count-cell)**2-(count-cell-1)**2)/(count*count)
    mass = np.repeat(local_mass/count,count)
    c_source = np.repeat(c,count)
    x_source = np.tile(x,count)
    c_edge, x_edge = float(u), float(v)
    quadrants = list(product((False,True), repeat=2))
    costs = []
    differences = []
    for c_event, x_event in quadrants:
        c_dest = np.maximum(c_edge,c_source) if c_event else np.minimum(c_edge,c_source)
        x_dest = np.maximum(x_edge,x_source) if x_event else np.minimum(x_edge,x_source)
        costs.append(abs(c_dest-c_source)+abs(x_dest-x_source))
        differences.append(int(x_event)-int(c_event))
    size = count*count
    cols = np.arange(4*size)
    conservation = csr_matrix((np.ones(4*size),(cols//4,cols)), shape=(size,4*size))
    result = linprog(np.column_stack(costs).ravel(), A_eq=conservation, b_eq=mass,
                     A_ub=np.tile(differences,size)[None,:], b_ub=[0], bounds=(0,None))
    assert result.success, result.message
    return result.fun


def main():
    rows = []
    tail_lower, tail_upper = 1-H, 1-H+2*max(RADII)
    cap = F(3,20)
    assert (2*tail_lower/(Q*Q)+1/R)*cap > tail_upper/R-tail_lower**2/(Q*Q)
    assert 2*tail_upper+cap < Q*Q/R
    for radius in RADII:
        u, v = H-R-2*radius, H-Q-2*radius
        fallback = rates(radius)
        gap = fallback[3]-fallback[2]
        lo, hi, cost_lo, cost_hi, witness_cost, flipped_gap, gap_bound = cutoff_and_cost(u,v,gap,radius)
        independent_values = [independent_grid(u,v,n) for n in GRID]
        for result, n in zip(independent_values,GRID,strict=True):
            quantization = 1/(4*n)+1e-9
            assert float(cost_lo)-quantization <= result <= float(cost_hi)+quantization
        rows.append([radius,gap,output_bound(lo,floor),output_bound(hi,ceil),
                     output_bound(cost_lo,floor),output_bound(cost_hi,ceil),output_bound(witness_cost,ceil),
                     f'{float(flipped_gap):.14f}',output_bound(gap_bound,floor),*[f'{v:.14f}' for v in independent_values]])
    with Path(__file__).with_name('regional-read-shift.csv').open('w',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('sensor_radius','reference_fallback_gap','cutoff_lower','cutoff_upper',
                         'radius_lower','radius_upper','feasible_reversal_cost','reversed_fallback_gap',
                         'gap_lower_at_1pct_distribution_shift',
                         *(f'grid_{n}_radius' for n in GRID)))
        writer.writerows(rows)
    print('Checked 12 independent four-quadrant transports against exact reference-law integrals.')
    print('Worst-case fallback gap at 1% law shift and 1% sensor noise exceeds', rows[-1][8])
    print('Sharp flow redistribution radii (% of total flow):', ', '.join(f'{100*float(row[4]):.8f}' for row in rows))


if __name__=='__main__':
    main()
