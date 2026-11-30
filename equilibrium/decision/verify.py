"""Independent archive checks of physical scores, stopping traces, and sharp witnesses."""
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from analyze import load
from elastic import HERE, N, K, FAMILIES, risk
from propose import problem,proposals
from qualify import field
from validation import Validator
from darcy import solve,volume,releases,transform,quantize,Audit,masks
from stopped import catalogue,proposals_for
from piv import CACHE,DEST,selections


def fixed():
    archive=load('elastic')
    ambiguity=load('ambiguity')['rows']
    vectors=np.load(HERE/'witnesses.npz',allow_pickle=False)
    y,x=np.indices((12,24))
    quads=(2*(y>=6)+(x>=12)).ravel()
    split=np.where((quads==0)&(x.ravel()>=6),4,quads)
    n=0
    for r,entry in zip(archive,ambiguity,strict=True):
        seed=r['seed']
        assert entry['seed']==seed
        cat,s=catalogue(12,seed,r['family'],r['defect'])
        des=proposals(seed,r['family'],'galerkin',16,[16],count=N)[0]
        values=Validator(12,s).band_values(des['rho'],np.vstack([np.ones(cat.n),cat.maps]),cat.Z)
        np.testing.assert_allclose(values,r['scores'],rtol=2e-11)
        base=1e-9+(1-1e-9)*des['rho']**3
        w=field(cat,base)
        en=w.primal*base
        en/=en.sum()
        for name,exp in r['targets'].items():
            target=exp['target']
            for mode,labels in [('four',quads),('split',split)]:
                cert=entry['tests'][name][mode]
                if cert['label']=='opposite':
                    for side in ('accept','reject'):
                        vec=vectors[f'{seed}_{name}_{mode}_{side}']
                        assert np.all(vec>0)
                        mass=lambda p: np.bincount(labels,weights=p)
                        np.testing.assert_allclose(mass(vec),mass(en),rtol=1e-12,atol=1e-12)
                        vals=1/(cat.maps@vec) if side=='accept' else (1/cat.maps)@vec
                        assert (np.sort(vals)[-K:].mean()*values[0]<=target)==(side=='accept')
                        n+=1
                else:
                    assert cert['label']=='accept' and cert['upper']*values[0]<target
            truth=np.sort(values[1:])[-K:].mean()
            for d in exp['checks'].values():
                assert d['accept']==(truth<=target) and len(d['ids'])==len(set(d['ids']))
                for i,(lo,hi,_,_) in enumerate(d['records']):
                    assert lo<=truth+1e-9 and hi>=truth-1e-9
                    assert (lo<=target<hi)==(i+1<len(d['ids']))
            label=entry['tests'][name]['full']['label']
            assert (len(exp['checks']['full']['ids'])==1)==(label!='opposite')
    assert n==len(vectors.files)
    print('Elastic scores independently reassembled, threshold paths and',n,'strict witness allocations verified.')


def stopped():
    rows=load('stopped')
    for r in rows:
        cc,s=catalogue(12,r['seed'],r['family'],r['defect'])
        fine,_=catalogue(24,r['seed'],r['family'],r['defect'])
        validator=Validator(24,s)
        for st,rho,ok,order in proposals_for(cc,s):
            ref=r['audit'][str(st)]
            values=validator.band_values(rho,fine.maps,fine.Z)
            np.testing.assert_allclose(values,ref['scores'],rtol=2e-11)
            assert ref['feasible']==ok and hashlib.sha256(rho.tobytes()).hexdigest()==ref['density']
        for run in r['methods'].values():
            for p in run['steps']:
                ref=r['audit'][str(p['step'])]
                assert p['density']==ref['density']
                assert p['accept']==(ref['feasible'] and np.sort(ref['scores'])[-K:].mean()<=r['target'])
        one,two=r['methods']['joint'],r['methods']['simple']
        assert [s['ids'] for s in one['steps']]==[s['ids'] for s in two['steps']]
    print(len(rows)*7,'stopped checkpoints audited on the 48 by 24 grid; all six delivery paths verified.')


def darcy():
    raw=volume('berea')
    validator=Audit()
    n=0
    for row in load('darcy'):
        z,y,x=row['zyx']
        cut=np.asarray(raw[z,y:y+64,x:x+64])
        assert hashlib.sha256(cut.tobytes()).hexdigest()==row['crop_sha256']
        a=.2+1.8*(cut>0).reshape(16,4,16,4).mean(axis=(1,3))
        rec=[]
        scores=[]
        for g in range(8):
            ag=transform(a,g)
            c,en=solve(ag)
            np.testing.assert_allclose(c,row['scale'],rtol=1e-11)
            rec.append(releases(en,row['scale']))
            scores.append([validator.score(ag*np.where(mask,.18,1.))/row['scale'] for mask in masks()])
        np.testing.assert_allclose(scores,row['actions'],rtol=1e-11)
        scores=np.asarray(scores)
        codes=quantize(scores)
        for t in row['thresholds']:
            truth=scores.max(axis=1)<=t['target']
            assert np.array_equal(truth,t['accept'])
            for mode,p in t['policies'].items():
                signal=[r.get('pooled' if mode=='fixed' else mode,g) for g,r in enumerate(rec)]
                depths=[]
                for g in range(8):
                    root=[i for i in range(8) if signal[i]==signal[g]]
                    disagree=[(a,b) for a in root for b in root if truth[a]!=truth[b]]
                    # With only two legal probes this is exhaustive, independent of the planner.
                    depth=0 if not disagree else 1 if any(all(codes[a,j]!=codes[b,j] for a,b in disagree) for j in (0,1)) else 2
                    assert all(np.any(codes[a]!=codes[b]) for a,b in disagree)
                    depths.append(depth)
                    path=p['paths'][g]
                    for j,value in path:
                        assert codes[g,j]==value
                        root=[i for i in root if codes[i,j]==value]
                    assert all(truth[i]==truth[g] for i in root)
                if mode!='fixed':
                    assert max(depths)==p['depth']
                assert p['depth']==max(map(len,p['paths']))
            n+=8
    print(n,'Darcy installations/thresholds verified, including both possible first probes.')


def pairs():
    from scipy.optimize import minimize_scalar
    items=load('pairs')['rows']
    replays={r['seed']:r for r in load('pair_replay')['rows']}
    observed={r['seed']:r for r in load('elastic')}
    grid=np.arange(288).reshape(12,24)
    neighbors=[(int(a),int(b)) for x,y in [(grid[:,:-1],grid[:,1:]),(grid[:-1],grid[1:])]
               for a,b in zip(x.ravel(),y.ravel())]
    count=0
    for r in items:
        if r['full']=='opposite':
            assert not r['pivotal']
            continue
        seed=r['seed']
        o=observed[seed]
        c,_=catalogue(12,seed,o['family'],o['defect'])
        des=proposals(seed,o['family'],'galerkin',16,[16],count=N)[0]
        base=1e-9+(1-1e-9)*des['rho']**3
        w=field(c,base)
        en=base*w.primal
        en/=en.sum()
        target=r['target']
        found=set()
        for a,b in neighbors:
            m=en[a]+en[b]
            left=en.copy()
            left[a],left[b]=0.,m
            right=en.copy()
            right[a],right[b]=m,0.
            upper=max(np.sort((1/c.maps)@v)[-K:].mean() for v in (left,right))
            if upper<target:
                continue
            def parallel(z):
                return np.sort(1/(c.maps@((1-z)*left+z*right)))[-K:].mean()
            if r['full']=='accept' or min(parallel(0.),parallel(1.),minimize_scalar(
                    parallel,bounds=(0,1),method='bounded',options={'xatol':1e-13}).fun)<target:
                found.add((a,b))
        assert found=={tuple(v['pair']) for v in r['pivotal']}
        if found:
            rr=replays[seed]
            assert rr['full']==[-1] and len(rr['merges'])==len(found)+1
            for row in rr['merges']:
                assert (len(row['ids'])>1)==(tuple(row['pair']) in found)
                for j,(lo,hi) in enumerate(row['intervals']):
                    assert lo<=o['risk']+1e-8 and hi>=o['risk']-1e-8
                    assert (lo<=o['targets']['near']['target']<hi)==(j+1<len(row['ids']))
            count+=len(found)
    print(count,'pivotal single merges verified against all 540 neighbors on every initially decisive record.')


def piv():
    data=load('piv')
    old={r['id'] for r in json.loads((HERE.parent/'fieldstudy/fluid/controlled_sources.json').read_text())}
    for r in data['rows']:
        for seg in r['segments']:
            file=(CACHE if r['id'] in old else DEST)/f"{r['id']}_{seg['start']}.f32"
            with file.open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==seg['sha256']
            v=np.memmap(file,mode='r',dtype='<f4',shape=(800,*r['shape'][1:]))[:,8:56,32:112]
            k=np.mean([np.dot(frame.ravel().astype(float),frame.ravel().astype(float)) for frame in v])/(2*48*80)
            np.testing.assert_allclose(k,seg['energy'],rtol=1e-13)
    assert selections(data['rows'])==data['choices'] and len(data['rows'])==96 and len(data['choices'])==10
    print('192 PIV payload hashes, energies, temporal choices and cross-Reynolds choices verified.')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('parts',nargs='*',default=['fixed','stopped','darcy','pairs','piv'])
    jobs={'fixed':fixed,'stopped':stopped,'darcy':darcy,'pairs':pairs,'piv':piv}
    for name in p.parse_args().parts:
        jobs[name]()
