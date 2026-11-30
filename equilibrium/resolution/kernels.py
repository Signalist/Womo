"""Post hoc, matched implementation check; read existing audited surfaces only."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from fixed import HERE, run_rows
from stopped import deploy, digest


def main(dest):
    prior=json.loads((HERE.parent/'refinement'/'test_designs.json').read_text())
    def ticket(seed,index):
        started,cpu=perf_counter(),process_time()
        r=prior[index]
        assert r['seed']==seed
        methods={}
        for m in np.random.default_rng(seed+512007).permutation(
                ['half_x','half_y','half_x_pair','half_y_pair','full']):
            trace,q=deploy(seed,r['family'],m,r['target'])
            for st,rho,valid,yes,lo,hi in trace:
                ref=r['checkpoints'][str(st)]
                assert valid==ref['feasible'] and digest(rho)==ref['density']
                assert yes is not None and yes==(valid and ref['truth']<=r['target'])
                if lo is not None:
                    vals=np.array(ref['values'])
                    assert np.all(lo<=vals) and np.all(hi>=vals)
            q['checked']=[t[0] for t in trace]
            methods[str(m)]=q
        for name in ('half_x','half_y'):
            assert all(methods[name][key]==methods[name+'_pair'][key] for key in
                       ('fine','direct_rhs','checked','accepted'))
        assert methods['full']['fine']==r['checks']['transport']['fine']
        return dict(seed=seed,k=r['k'],family=r['family'],methods=methods,cpu=process_time()-cpu,
                    elapsed=perf_counter()-started)
    run_rows(dest/'kernels.json',94000,32,ticket)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=HERE)
    main(p.parse_args().output)
