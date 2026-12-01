"""Prospective regional pressure tests on the original mapped Bolstern section."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE
from read_one import LIMIT, MENU
from read_one_study import write
from regional_calibrate import competitors, interval, witnesses
from regional_holdout import Transfer, sources
from regional_joint_pair import charges, solve
from regional_local import schedule
from regional_rocks import fields

URL = 'https://zenodo.org/records/6361423/files/IP_HT_inv_results_Bolstern.zip'
DIGEST = '527b8c1ee275e5099facecce494e33cf8779e4def894624e03353682439802df'


def tiles():
    path = HERE.parents[1]/'.cache'/'analog-sections'/URL.rsplit('/',1)[1]
    if not path.is_file():
        path.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(URL,timeout=60) as stream:
            data = stream.read()
        assert sha256(data).hexdigest()==DIGEST
        path.write_bytes(data)
    assert sha256(path.read_bytes()).hexdigest()==DIGEST
    with ZipFile(path) as z:
        values = np.fromstring(z.read('Data/bolstern_data/bolstern_K.txt').decode(),sep=' ')
    assert tuple(values[:2])==(400,151)
    grid = values[2:].reshape(151,400)
    assert np.all(grid>0) and np.all(grid[140:]==0.00025)
    # Figure 2b, 20 m by 7 m, 5 cm cells; discard the uniform extension below.
    grid = grid[:140]
    for i in range(48):
        y,x = 6+(i//12)*N,8+(i%12)*N
        a = grid[y:y+N,x:x+N]
        yield i,y,x,sha256(a.astype('<f8').tobytes()).hexdigest(),a/np.sqrt(a.min()*a.max())


def main():
    begin = process_time()
    wall = perf_counter()
    models = sources()
    engines = {'head':Independent(N),'flow':Plenum()}
    out = []
    budget = dict(lp=0)
    times = {}
    def measured(name,func,*args):
        c,w = process_time(),perf_counter()
        result = func(*args)
        item = times.setdefault(name,[0,0,0])
        item[0] += 1
        item[1] += process_time()-c
        item[2] += perf_counter()-w
        return result
    for i,y,x,sha,a in tiles():
        row,raw = measured('field_pair',fields,engines,a)
        for key,source,g,cuts,_ in models:
            rid = key[-1]
            loc = MENU[rid]
            q = row['mass'][loc[0]]
            assert q>0
            cuts = Transfer(source,row,loc).cuts(cuts)
            arms = schedule(rid,q,cuts)
            comparators = {}
            entry = dict(tile=i,y=y,x=x,sha256=sha,read=rid,arms=[])
            for arm,positions in zip(('matched','uniform'),arms,strict=True):
                missing = [dict(s=s,k=k) for s,k in positions if (s,k) not in comparators]
                comparators.update(measured('conditional_'+arm,competitors,row,loc,missing,budget))
                subset = {p:comparators[p] for p in positions}
                refs = witnesses('Bolstern',i,rid,subset)['comparators']
                if arm=='matched':
                    entry['transfer'] = {n:measured('transfer_price',interval,row,loc,g,cuts,subset,f)
                                         for n,f in raw.items()}
                for group in sorted({loc[0],g}):
                    proof = measured('joint_lp_'+arm,solve,row,loc,group,refs)
                    bounds = measured('joint_price_'+arm,charges,row,loc,group,proof,refs,raw)
                    lo = min(b[0] for b in bounds.values())
                    hi = max(b[1] for b in bounds.values())
                    status = 'necessary' if lo>LIMIT else 'pair feasible' if hi<=LIMIT else 'unresolved'
                    entry['arms'].append(dict(arm=arm,group=group,bounds=bounds,proof=proof,status=status))
            entry['comparators'] = witnesses('Bolstern',i,rid,comparators)['comparators']
            out.append(entry)
        assert budget['lp']+sum(len(e['arms']) for e in out)<=70000 and process_time()-begin<2000
    write(HERE/'regional-bolstern.json.gz',dict(rows=out,conditional=budget['lp'],solves=96,
          joint=sum(len(e['arms']) for e in out),times=times,cpu=process_time()-begin,wall=perf_counter()-wall))


if __name__=='__main__':
    main()
