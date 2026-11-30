import json,os,sys,subprocess,runpy,math,tempfile,resource
from time import perf_counter,process_time
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
STAGES=['pilot','development','tail_smoke','certify','linear','closed_dev','major_dev','validate_dev']
if len(sys.argv)>1:
    from material import Catalogue
    from physical import Elastic
    from validation import Validator
    counts=defaultdict(lambda:dict(factors=0,rhs=0))
    def record(name,ny,n,r):
        a=counts[f'{name}_{ny}']
        a['factors']+=n
        a['rhs']+=n*r
    actual=Elastic.solve
    def physical(self,x,Z):
        record('primary',self.ny,1,Z.shape[1])
        return actual(self,x,Z)
    Elastic.solve=physical
    original=Catalogue.displacement
    def displacement(self,young):
        record('catalogue',self.sys.ny,1,self.force.shape[1])
        return original(self,young)
    Catalogue.displacement=displacement
    def wrapped(method):
        def audit(self,rho,maps,Z):
            record('audit',math.isqrt(len(rho)//2),len(maps),Z.shape[1])
            return method(self,rho,maps,Z)
        return audit
    for key in ['values','fast_values','band_values']:
        setattr(Validator,key,wrapped(getattr(Validator,key)))
    stage=sys.argv[1]
    t=process_time()
    runpy.run_path(str(ROOT/'equilibrium/tests'/f'{stage}.py'),run_name='__main__')
    Path(stage+'.cost').write_text(json.dumps(dict(counts=counts,cpu=process_time()-t)))
else:
    scratch=Path(tempfile.mkdtemp(prefix='development-rebuild-',dir=ROOT/'.tmp'))
    for name in ['results','data','runs']:
        (scratch/'equilibrium'/name).mkdir(parents=True)
    rows=[]
    for stage in STAGES:
        t=perf_counter()
        with (ROOT/'equilibrium/runs'/f'rebuild_{stage}.log').open('w') as log:
            p=subprocess.run([sys.executable,__file__,stage] if os.path.isabs(__file__) else [sys.executable,str(Path(__file__).resolve()),stage],
                             cwd=scratch,stdout=log,stderr=subprocess.STDOUT)
        assert p.returncode==0,stage
        r=json.loads((scratch/(stage+'.cost')).read_text())
        r.update(stage=stage,seconds=perf_counter()-t,exit_code=p.returncode)
        rows.append(r)
        (ROOT/'equilibrium/results/rebuild.json').write_text(json.dumps(rows,indent=1))
        print(stage,r['seconds'],flush=True)
