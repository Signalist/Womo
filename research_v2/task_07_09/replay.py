"""Regenerate observations from selected IDs, refit all policies, rescore all adaptive updates."""
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from environment import Evaluator,Experiment,physical,pool
from policy import weak,infer
cfg=json.loads(Path('config.json').read_text())

def work(args):
    (family,level,seed),tracks=args
    c=physical(seed,family,level);env=Experiment(pool(seed),c,seed,96,.025);evaluator=Evaluator(c,seed)
    groups={};checks=[];upd=[];digest=hashlib.sha256()
    ids=sorted({i for row in tracks for i in row['new_ids']})
    for i in ids:
        obs,s=env.ask(i);g,energy=weak(obs,.025);groups[i]=g
        digest.update(np.asarray([i],dtype='<i4').tobytes()+obs.astype('<f8').tobytes())
    selected=defaultdict(list)
    for row in tracks:
        method=row['method'];selected[method].extend(row['new_ids'])
        gs=np.array([groups[i] for i in selected[method]])
        base,wide,gate,details=infer(gs,energy,cfg['working'][family],cfg)
        assert np.allclose(base,row['base'],rtol=1e-10,atol=1e-12) and np.allclose(wide,row['wide'],rtol=1e-10,atol=1e-12)
        assert gate==row['gate'] and details['unexplained']==row['unexplained']
        if method=='adaptive':
            use=wide if gate else base
            err,fail=evaluator.score(use);counter,counter_failed=evaluator.score(base if gate else wide)
            upd.append(dict(family=family,level=level,seed=seed,n=row['n'],gate=gate,**err,failed=fail,
                            alternate_forced=counter['forced'],alternate_failed=counter_failed))
    return dict(family=family,level=level,seed=seed,unique_queries=len(ids),verified_updates=len(tracks),obs_sha256=digest.hexdigest()),upd

def main():
    tracks=defaultdict(list)
    for f in sorted(Path('outputs').glob('final*/trace.jsonl')):
        for line in f.read_text().splitlines():
            r=json.loads(line);tracks[r['family'],r['level'],r['seed']].append(r)
    dig=[];updates=[]
    with ProcessPoolExecutor(5) as ex:
        for d,u in ex.map(work,tracks.items()):dig.append(d);updates.extend(u)
    for file,data in [('replay.csv',dig),('adaptive_updates.csv',updates)]:
        with open(file,'w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    score={(r['family'],r['level'],r['seed'],r['n']):r for r in updates}
    for f in Path('outputs').glob('final*/metrics.jsonl'):
        for line in f.read_text().splitlines():
            r=json.loads(line)
            if r['method']!='adaptive':continue
            z=score[r['family'],r['level'],r['seed'],r['n']]
            assert all(np.isclose(r[k],z[k],rtol=1e-10,atol=1e-12) for k in ['free','forced','parameter','failed'])
    print('replayed',sum(x['unique_queries'] for x in dig),'hidden-label calls;',len(updates),'independent-condition adaptive scores')
if __name__=='__main__':main()
