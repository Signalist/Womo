"""Independent two-action ambiguity checker and repeat physical assembly."""
import hashlib
import json
import numpy as np
from service import ARMS,HERE,HIST,MASKS,SELECTED,THRESHOLDS,darcy,material_at,signature,volume

def path_length(group,values,yes,state):
    opposite = [(a,b) for a in group for b in group if yes[a]!=yes[b]]
    if not opposite:
        return 0
    assert all(np.any(values[a]!=values[b]) for a,b in opposite)
    if any(all(values[a,j]!=values[b,j] for a,b in opposite) for j in range(2)):
        return 1
    j = next(j for j in range(2) if len(set(values[group,j]))>1)
    child = [i for i in group if values[i,j]==values[state,j]]
    return 1+int(any(yes[i]!=yes[state] for i in child))

def main():
    data = json.loads((HERE/'service.json').read_text())
    noise = json.loads((HERE/'precision.json').read_text())
    noise_rows = {(r['core'],r['section'],r['threshold'],r['arm']):r for r in noise['rows']}
    assert len(noise_rows)==640
    solver = darcy.Audit()
    rocks = {c:volume(c) for c in ('berea','bei')}
    records = 0
    for r in data['rows']:
        a,meta = material_at(rocks[r['core']],r['core'],r['section'])
        assert meta['sha256']==r['sha256'] and meta['zyx']==r['zyx']
        scale = solver.score(a)
        np.testing.assert_allclose([r['scale'],r['direct_scale']],scale,rtol=1e-11)
        physical = []
        for g in range(8):
            ag = darcy.transform(a,g)
            _,en = darcy.solve(ag)
            for arm in ARMS[2:]:
                sig = signature(arm,en,scale,HIST if arm=='historical' else SELECTED)
                assert sig.hex()==r['templates'][arm][g]
            physical.append([solver.score(ag*np.where(m,.18,1.))/scale for m in MASKS])
        np.testing.assert_allclose(physical,r['scores'],rtol=1e-11)
        codes = np.rint(1e6*np.array(physical)).astype(int)
        risk = np.max(physical,axis=1)
        assert len({tuple(row[:3]) for row in r['records']})==240
        for g,t,idx,v,elapsed,n,path,digest in r['records']:
            arm = ARMS[idx]
            yes = risk<=THRESHOLDS[t]
            assert elapsed>0 and yes[g]==bool(v)
            if idx<2:
                seq = [idx] if physical[g][idx]>THRESHOLDS[t] else [idx,1-idx]
                assert n==0 and [j for j,_ in path]==seq
            else:
                assert n==int(len(set(yes))>1)
                if n:
                    sig = r['templates'][arm][g]
                    assert digest==hashlib.sha256(bytes.fromhex(sig)).hexdigest()[:16]
                    group = [i for i,s in enumerate(r['templates'][arm]) if s==sig]
                    assert len(path)==path_length(group,codes,yes,g)
                else:
                    assert path==[] and digest is None
            for j,value in path:
                assert abs(value-physical[g][j])<1e-11
            records+=1
        for arm in ('historical','selected'):
            values = np.array([np.frombuffer(bytes.fromhex(s),dtype='>i4')[-1] for s in r['templates'][arm]],int)
            for h,d in enumerate(noise['radii']):
                ys = np.arange(values.min()-d,values.max()+d+1)
                bits = (np.abs(ys[:,None]-values[None,:])<=d) @ (1<<np.arange(8))
                groups = [[g for g in range(8) if b&(1<<g)] for b in np.unique(bits) if b]
                for t,target in enumerate(THRESHOLDS):
                    yes = risk<=target
                    z=noise_rows[r['core'],r['section'],t,arm]
                    longest = [max(path_length(group,codes,yes,g) for group in groups if g in group) for g in range(8)]
                    assert longest==z['worst_lengths'][h]
                    assert (max(longest)>0)==(z['verdict_radius'] is not None and d>=z['verdict_radius'])
    print(f'{records} service verdicts and direct stopping traces, 3,200 exhaustively corrupted settings checked.')

if __name__=='__main__':
    main()
