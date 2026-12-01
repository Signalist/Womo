"""Separate a common pressure-scale error from the finite-resolution energy read."""
import csv
from fractions import Fraction
from time import process_time

import numpy as np

from fixed_geometry import nominal_field
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, UNIT
from read_one import LIMIT
from regional_mesh import materials
from regional_read_compile import STEP


def key(row):
    return row['site'],int(row['grid']),int(row['column']),int(row['k']),int(row['bin'])


def reprice():
    tolerance = Fraction(LIMIT,UNIT)
    with (HERE/'regional-read-compiled-repair.csv').open() as f:
        repaired = {key(r):r for r in csv.DictReader(f)}
    cases = {}
    with (HERE/'regional-read-compiled.csv').open() as f:
        for row in csv.DictReader(f):
            identity = key(row)
            fix = repaired.pop(identity,None)
            code, upper = (fix['repaired_code'],fix['repaired_upper']) if fix else (
                           row['code'],row['bound_upper'])
            lower = 1+Fraction(int(code)*STEP,UNIT)
            upper = 1+Fraction(int(upper),UNIT)
            slack = tolerance-(upper-lower)
            assert 0<slack<tolerance and 1<=lower<=upper
            eta = slack/(2*lower-slack)
            def shortfall(e):
                return upper-(1-e)/(1+e)*lower
            assert shortfall(eta) == tolerance and shortfall(eta+Fraction(1,UNIT))>tolerance
            current = cases.get(identity[:3])
            if current is None or eta<current[0]:
                cases[identity[:3]] = (eta,*identity[3:],lower,upper)
    assert not repaired and len(cases)==12
    necessary = tolerance/(2-tolerance)
    rows = [dict(site=site,grid=grid,column=col,k=k,bin=j,scale_error_sufficient=str(eta),
                 lower=str(lower),upper=str(upper),universal_necessary=str(necessary))
            for (site,grid,col),(eta,k,j,lower,upper) in sorted(cases.items())]
    with (HERE/'regional-pressure-scale.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    eta = min(v[0] for v in cases.values())
    assert 0<eta<necessary
    print('All-case sufficient percent',100*float(eta),'necessary ceiling percent',100*float(necessary))
    return eta


def verify_unit_rescaling(eta):
    p = float(eta)
    for _,material in materials():
        for engine in (Independent(N),Plenum()):
            nominal,energy = nominal_field(engine,material)
            for scale in (1-p,1+p):
                pr,field = nominal_field(engine,material/scale)
                np.testing.assert_allclose(pr,nominal*scale,atol=0,rtol=1e-9)
                np.testing.assert_allclose(field,energy,atol=1e-11,rtol=1e-9)


if __name__=='__main__':
    start = process_time()
    verify_unit_rescaling(reprice())
    cpu = process_time()-start
    assert cpu<=30
    print('Verified 12 nominal flows across both original windows. CPU',round(cpu,2))
