import argparse
import json
from time import perf_counter,process_time
from pathlib import Path
import numpy as np
from elasticity import Condition,Mesh,oc
from reference import Reference

def run(seed):
    c=Condition.draw(seed)
    mesh=Mesh(16,c)
    rng=np.random.default_rng(seed)
    x=rng.uniform(.22,.8,mesh.nx*mesh.ny)
    J,g,u,rho,en=mesh.solve(x)
    jr,ur=Reference(16,c).solve(rho)
    internal=np.zeros_like(u)
    young=1e-9+(1-1e-9)*rho**3
    np.add.at(internal,mesh.dofs,(u[mesh.dofs]@mesh.ke)*young[:,None])
    residual=internal-mesh.force
    fixed=np.setdiff1d(np.arange(u.size),mesh.free)
    reaction=np.zeros_like(u)
    reaction[fixed]=residual[fixed]
    d=rng.normal(size=len(x))
    d/=abs(d).max()
    errors=[]
    for h in [.02,.01,.005,.0025]:
        jp=mesh.solve(x+h*d)[0]
        errors.append(abs(jp-J-h*(g@d)))
    slope=np.log2(errors[-2]/errors[-1])
    new=oc(mesh,np.full(len(x),c.volume),g)
    e=dict(seed=seed,work=J,ref_rel=abs(jr/J-1),u_rel=np.linalg.norm(u-ur)/np.linalg.norm(u),
           force_err=np.linalg.norm((reaction+mesh.force).reshape(-1,2).sum(axis=0)),
           residual=np.linalg.norm(residual[mesh.free])/np.linalg.norm(mesh.rhs),
           energy_rel=abs(young@en/J-1),taylor=slope,volume_err=abs((mesh.H@new).mean()-c.volume))
    assert max(e[k] for k in ['ref_rel','u_rel','force_err','residual','energy_rel','volume_err'])<1e-7,e
    assert 1.85<slope<2.15,e
    return e

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('count',type=int)
    p.add_argument('name')
    args=p.parse_args()
    wall,cpu=perf_counter(),process_time()
    rows=[run(1000+k) for k in range(args.count)]
    Path('results/'+args.name+'.json').write_text(json.dumps(dict(rows=rows,wall=perf_counter()-wall,cpu=process_time()-cpu),indent=2))
    print(len(rows),'passed', rows[-1])
