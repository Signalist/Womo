import numpy as np
from service import volume,write
from strip_model import MAPS,Pressure,Reference,specimen,tail

def main():
    raw = volume('berea')
    solver,reference = Pressure(),Reference()
    rows = []
    for i in range(16):
        a,meta = specimen(raw,'berea',i,dev=True)
        scale = reference.score(a)
        truth = np.array([reference.score(a*m)/scale for m in MAPS])
        if i==0:
            np.testing.assert_allclose(solver.solve(a)[0],scale,rtol=1e-12)
            np.testing.assert_allclose([solver.solve(a*m)[0]/scale for m in MAPS],truth,rtol=1e-12)
        rows.append(dict(id=i,**meta,truth=truth.tolist(),risk=tail(truth),scale=scale))
    targets = np.round(np.quantile([r['risk'] for r in rows],[.25,.5,.75]),6).tolist()
    write('strip-development.json',dict(rows=rows,thresholds=targets,independent_solves=16*33,
                                      numerical_crosschecks=33))
    print(targets)
if __name__=='__main__':
    main()
