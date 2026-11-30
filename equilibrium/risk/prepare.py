"""Compile the fixed benchmark mesh coercivity constants, with operator hashes."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from energy import coercivity
from propose import problem


def identity(c):
    m=c.sys.mesh
    h=sha256()
    for a in [m.free,m.dofs,c.sys.strain]:
        h.update(a.tobytes())
    return h.hexdigest()


def compile_table(path):
    records={}
    for family in ['iid','clamp']:
        tic=perf_counter()
        c,s,_=problem(24,74100,family)
        lam=coercivity(c)
        records[identity(c)]=dict(ny=24,support=s,lam=lam,seconds=perf_counter()-tic)
    path.write_text(json.dumps(records,indent=2))


def get_constant(c,path):
    if path is None:
        return coercivity(c)
    entry=json.loads(Path(path).read_text()).get(identity(c))
    return entry['lam'] if entry else coercivity(c)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    compile_table(parser.parse_args().path)
