"""Check current native source signatures, all archived verdicts and method comparisons."""
import csv
from collections import Counter
import hashlib
import io
import subprocess
import json
import sys
from pathlib import Path
import numpy as np
from volumes import HERE,NAMES
from service_cases import PUBLISHED
from audit import risk,accepted
sys.path.insert(0,str(HERE/'fluid'))
from inputs import SIBLINGS

def read(p):return json.loads(p.read_text())

def verify():
    for repo,files in read(HERE/'fluid/sibling_inputs.json').items():
        for file,signature in files.items():
            path=SIBLINGS/repo/file
            with path.open('rb') as f:
                current=hashlib.file_digest(f,'sha256').hexdigest()
            if current==signature:
                continue
            if (repo,file)!=('womo-trans','continuation/results/raw_manifest.csv'):
                raise ValueError(f'{path}: input digest changed')
            # Later campaigns add and reorder rows in this shared, cumulative catalogue.
            rev='e444639dece8ae6fd8977f84b8e8db07e00a8400'
            historical=subprocess.check_output(['git','-C',str(SIBLINGS/repo),'show',f'{rev}:{file}'])
            assert hashlib.sha256(historical).hexdigest()==signature
            old=Counter(map(tuple,csv.reader(io.StringIO(historical.decode()))))
            with path.open(newline='') as stream:
                new=Counter(map(tuple,csv.reader(stream)))
            assert not old-new, 'historical file list lost or changed entries'
            print(f'Checked pinned source manifest and all {sum(old.values())-1} original entries; {sum((new-old).values())} later rows.')
    specs=read(HERE/'audit.json')
    pilot=read(HERE/'pilot.json')
    material_count=0
    for release in ('runs','published'):
        for name in NAMES:
            raw=specs[name]['rows']
            lookup={tuple(r['origin']):np.asarray(r['scores']) for r in raw}
            assert len(lookup)==24
            t=PUBLISHED[name] if release=='published' else pilot[name]['threshold']
            for kind,n in [('locations',1),('searches',3)]:
                rows=read(HERE/release/f'{name}_{kind}.json')
                assert len(rows)*n==24
                for i,arms in enumerate(rows):
                    base=arms['full']['trace']
                    assert set(arms)=={'full','compact','router','hosted','scalar'}
                    for mode,arm in arms.items():
                        trace=arm['trace']
                        assert len(trace)==len(base) and (len(trace)==n or trace[-1]['yes'])
                        assert not any(x['yes'] for x in trace[:-1]) and arm['seconds']>0
                        for j,x in enumerate(trace):
                            assert x['origin']==raw[i*n+j]['origin']
                            truth=lookup[tuple(x['origin'])]
                            assert x['yes']==accepted(risk(truth,name),name,t)
                            l,h=np.asarray(x['diag']['lo']),np.asarray(x['diag']['hi'])
                            assert np.all(l<=truth+2e-9) and np.all(h>=truth-2e-9)
                            if mode!='scalar':assert x['diag']['ids']==base[j]['diag']['ids']
                            material_count+=1
    steel_count=0
    for dataset in ('steel','steel_loaded'):
        rows=read(HERE/(dataset+'.json'))['rows']
        assert [r['i'] for r in rows]==list(range(2,18))
        for r in rows:
            for arm in r['methods'].values():
                for s in arm['steps']:
                    truth=r['reference'][str(s['step'])]
                    assert s['rho']==truth['rho'] and s['yes']==truth['yes'] and s['valid']==truth['valid']
                    if s['valid']:
                        vals=np.array(truth['scores'])
                        assert np.all(np.array(s['diag']['lo'])<=vals*(1+1e-9))
                        assert np.all(np.array(s['diag']['hi'])>=vals*(1-1e-9))
                    steel_count+=1
    obs=read(HERE/'fluid/observations.json')
    assert len({c['re'] for c in obs['wake']})==20 and sum(len(c['clips']) for c in obs['wake'])==60
    targets={}
    for c in obs['wake']:
        for v in c['clips']:
            scores=np.array(v['score'])
            assert np.all(abs(scores-v['means'])<=np.array(v['radius'])+1e-16)
            targets['wake',str(c['re'])+'_'+str(v['start'])]=int(np.argmax(abs(scores)))
    for re in set(r['re'] for r in obs['control']):
        rr=[r for r in obs['control'] if r['re']==re]
        for j in range(2):
            targets['control',f'{re}_{j}']=int(np.argmin([r['intervals'][j]['energy'] for r in rr]))
    for c in obs['convection']:
        for g in c['groups']:
            targets['convection',str(c['env'])+'_'+str(g['first'])]=int(np.argmax(g['score']))
    assert len(targets)==90
    rows=read(HERE/'fluid/tcp.json')['rows']
    assert len(rows)==len(targets) and set((r['kind'],r['key']) for r in rows)==set(targets)
    for r in rows:
        for arm in r['methods'].values():assert arm['winner']==targets[r['kind'],r['key']] and arm['seconds']>0
    live=read(HERE/'fluid/live.json')['rows'][0]['methods']
    assert all(c['winner']==targets['convection','0_0'] for c in live.values())
    print(f'Verified {material_count} candidate verdicts, {steel_count} elastic checkpoints, 90 fluid catalogues and four live designs-of-four runs.')
if __name__=='__main__':verify()
