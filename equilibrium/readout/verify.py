"""Recompute the readout partitions, physical truths, and two-probe depths independently."""
import hashlib
import json
import numpy as np
from model import (ARMS, HERE, HIST, MASKS, POSITIONS, THRESHOLDS, crop, darcy, volume)
from fetch_core import CACHE, FILES, digest

def load(name):
    return json.loads((HERE/f'{name}.json').read_text())

def bits_to_depth(mask,codes,labels):
    possible = [g for g in range(8) if mask & (1<<g)]
    pairs = [(a,b) for a in possible for b in possible if labels[a] != labels[b]]
    if not pairs:
        return 0
    if any(all(codes[a,j] != codes[b,j] for a,b in pairs) for j in range(2)):
        return 1
    assert all(np.any(codes[a]!=codes[b]) for a,b in pairs)
    return 2

def manual_code(arm,en,scale,selected):
    if arm in ('full','hosted'):
        values = en.flatten()/scale
    else:
        values = [en[darcy.ORBITS==i].sum()/scale for i in np.unique(darcy.ORBITS)]
        if arm!='pooled':
            index = selected if arm=='selected' else HIST
            values.append(sum(en.flat[k] for k in POSITIONS[index])/scale)
    return np.round(np.array(values)*1.e6).astype('>i4').tobytes()

def verify_development():
    report = load('development')
    old = json.loads((HERE.parent/'decision/darcy.json').read_text())
    positions = [set(p) for p in POSITIONS]
    assert len(set(map(frozenset, positions)))==2008
    total = np.zeros(len(positions),int)
    groups = np.array([sorted(p)+[256]*(4-len(p)) for p in positions])
    raw = volume('berea')
    for r in old:
        a,_ = crop(raw,'berea',r['id'],'solid')
        scale,en = darcy.solve(a)
        by_angle = [np.round(1.e6*np.append(darcy.transform(en,g).flatten(),0)[groups].sum(axis=1)/scale)
                    for g in range(8)]
        codes = np.array(by_angle).T
        masks = (codes[:,:,None]==codes[:,None,:]) @ (1 << np.arange(8))
        distinct,inverse = np.unique(masks,return_inverse=True)
        inverse = inverse.reshape(masks.shape)
        for t in r['thresholds']:
            actions = np.rint(1e6*np.array(r['actions'])).astype(int)
            costs = np.array([bits_to_depth(m,actions,t['accept']) for m in distinct])
            total += costs[inverse].max(axis=1)
    assert np.array_equal(total,[r[1] for r in report['aggregate']])
    assert int(np.argmin(total))==report['selected'] and min(total)==0
    assert report['totals']=={k:sum(sum(r[k]) for r in report['tasks']) for k in report['totals']}
    print('Verified 2,008 candidate worst-depth sums across 180 Berea settings.')

def verify_deployments():
    for name,_,size,sha in FILES:
        assert (CACHE/name).stat().st_size==size and digest(CACHE/name)==sha
    raw = {k:volume(k) for k in ('berea','bei')}
    for k,pore_label,expected in [('bei',1,66679025),('berea',0,12572994)]:
        assert all(v.max()<=1 for v in raw[k])
        assert sum(np.count_nonzero(v==pore_label) for v in raw[k])==expected
    p,d = load('predictions'),load('deployments')
    assert d['prediction_sha256']==digest(HERE/'predictions.json')
    selected = load('development')['selected']
    assert selected==p['selected'] and p['thresholds']==THRESHOLDS
    auditor = darcy.Audit()
    seen = set()
    for pred,run in zip(p['rows'],d['rows'],strict=True):
        key = tuple(pred[k] for k in ('core','law','section'))
        assert key==tuple(run[k] for k in ('core','law','section')) and key not in seen
        seen.add(key)
        core,law,section = key
        mat,meta = crop(raw[core],core,section,law)
        assert meta['sha256']==pred['sha256'] and meta['zyx']==pred['zyx']
        signals = {arm:[] for arm in ARMS}
        truth = []
        for g in range(8):
            installed = darcy.transform(mat,g)
            scale,en = darcy.solve(installed)
            c = auditor.score(installed)
            np.testing.assert_allclose([scale,c],pred['scale'],rtol=1.e-11)
            truth.append([auditor.score(installed*np.where(m,.18,1.))/pred['scale'] for m in MASKS])
            for arm in ARMS:
                signal = manual_code(arm,en,pred['scale'],selected)
                signals[arm].append(signal)
                assert signal.hex()==pred['modes'][arm]['signals'][g]
        np.testing.assert_allclose(truth,pred['scores'],atol=1.e-11,rtol=0)
        np.testing.assert_allclose(truth,np.array(run['audited'])[:,1:],atol=1.e-11,rtol=0)
        risk = np.max(truth,axis=1)
        action_codes = np.rint(np.array(truth)*1.e6).astype(int)
        keys = set()
        for g,t,arm,verdict,path,sent,received,time,payload_hash,nominal,member,reduction in run['records']:
            assert (g,t,arm) not in keys
            keys.add((g,t,arm))
            labels = risk<=THRESHOLDS[t]
            assert min(abs(risk-THRESHOLDS[t]))>1.e-11 and labels[g]==verdict
            signal = signals[arm][g]
            group = [i for i in range(8) if signal==signals[arm][i]]
            depth = bits_to_depth(sum(1<<i for i in group),action_codes,labels)
            assert len(path)<=depth<=pred['modes'][arm]['worst'][t]
            for j,value in path:
                assert value==action_codes[g,j]
                group = [i for i in group if action_codes[i,j]==value]
            assert all(labels[i]==verdict for i in group)
            online_path = 0 if arm=='hosted' else len(path)
            payload = bytes([verdict]) if arm=='hosted' else signal
            assert hashlib.sha256(payload).hexdigest()[:16]==payload_hash
            assert sent==2+2*online_path and received==len(payload)+4*online_path
            assert min(time,nominal,reduction)>0 and member>=0
        assert len(keys)==200
        for arm in ARMS:
            for t,threshold in enumerate(THRESHOLDS):
                actual = max(len(r[4]) for r in run['records'] if r[1:3]==[t,arm])
                signals_now = signals[arm]
                expected = max(bits_to_depth(sum(1<<i for i in range(8) if s==signals_now[i]),
                                             action_codes,risk<=threshold) for s in set(signals_now))
                assert actual==expected==pred['modes'][arm]['worst'][t]
    assert len(seen)==128
    print('Verified raw scan digests and phase count, 3,072 independent Q1 audits, 25,600 replies and 3,200 prospective depths.')

if __name__=='__main__':
    verify_development()
    verify_deployments()
