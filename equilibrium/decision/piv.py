"""All released frequencies, using the original four-second test windows."""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
import requests

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'fieldstudy'/'fluid'))
from fetch_control import BASE, REV, CACHE, index, fetch

DEST=CACHE.parents[1]/'decision-piv'
OLD={}
PINNED={}


def scores(arr):
    crop=arr[:,8:56,32:112]
    assert crop.shape==(800,48,80) and np.isfinite(crop).all()
    energy=float(np.square(crop,dtype=np.float64).mean()/2)
    frames=crop.reshape(800,-1).astype(float)
    alt=np.einsum('ij,ij->i',frames,frames).mean()/(2*frames.shape[1])
    np.testing.assert_allclose(alt,energy,rtol=1e-13)
    return energy


def measure(row):
    fields=[]
    for start in (800,2800):
        n,h,w=row['shape']
        shape=(800,h,w)
        count=800*h*w*4
        loc=row['v_offset']+start*h*w*4
        dest=DEST/f"{row['id']}_{start}.f32"
        if row['id'] in OLD:
            seg=next(s for s in OLD[row['id']]['segments'] if s['start']==start)
            assert seg['offset']==loc and seg['bytes']==count
            dest=CACHE/seg['local']
        expected=PINNED.get((row['id'],start))
        if row['id'] in OLD:
            expected=seg['sha256']
        if dest.exists() and expected:
            with dest.open('rb') as stream:
                valid=hashlib.file_digest(stream,'sha256').hexdigest()==expected
        else:
            valid=dest.exists() and dest.stat().st_size==count
        if not valid:
            data=fetch(BASE+row['file'],count,(loc,row['file_bytes']))
            if expected and hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError(f"Byte range hash mismatch for {row['id']} at frame {start}")
            tmp=dest.with_suffix('.part')
            tmp.write_bytes(data)
            tmp.replace(dest)
        assert dest.stat().st_size==count
        with dest.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        val=scores(np.memmap(dest,mode='r',dtype='<f4',shape=shape))
        if row['id'] in OLD:
            assert digest==seg['sha256']
        fields.append(dict(start=start,time=row['t0']+row['dt']*start,bytes=count,
                           offset=loc,sha256=digest,energy=val))
    return dict(**row,segments=fields)


def selections(rows):
    groups={}
    for r in rows:
        groups.setdefault(r['re'],{})[r['frequency']]=[x['energy'] for x in r['segments']]
    out=[]
    for re,opts in sorted(groups.items()):
        near=min((q for q in groups if q!=re),key=lambda q:(abs(q-re),q))
        shared=set(opts).intersection(groups[near])
        foreign=min(sorted(shared),key=lambda f:groups[near][f][0])
        early=min(sorted(opts),key=lambda f:opts[f][0])
        late=min(sorted(opts),key=lambda f:opts[f][1])
        def regret(f):
            return opts[f][1]/opts[late][1]-1
        out.append(dict(re=re,frequencies=sorted(opts),early=early,late=late,nearest_re=near,
                        transferred=foreign,regret=regret(early),transferred_regret=regret(foreign),
                        lowest_regret=regret(min(opts)),vs_lowest=1-opts[early][1]/opts[min(opts)][1]))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=HERE)
    out=parser.parse_args().output
    out.mkdir(parents=True,exist_ok=True)
    if (HERE/'piv.json').exists():
        for r in json.loads((HERE/'piv.json').read_text())['rows']:
            for seg in r['segments']:
                PINNED[r['id'],seg['start']]=seg['sha256']
    t,cpu=perf_counter(),process_time()
    DEST.mkdir(exist_ok=True,parents=True)
    OLD.update({r['id']:r for r in json.loads((HERE.parent/'fieldstudy/fluid/controlled_sources.json').read_text())})
    census=json.loads((HERE/'cylinder_index.json').read_text())
    wanted={}
    for item in census['rows']:
        for f in item['ids']:
            re,hz=f.removesuffix('.h5').split('_')
            wanted[f]=int(re),float(hz)
    response=requests.get(f'https://huggingface.co/api/datasets/AI4Science-WestlakeU/RealPDEBench/tree/{REV}/controlled_cylinder/hf_dataset/real',timeout=30)
    response.raise_for_status()
    assets=[e for e in response.json() if e['path'].endswith('.arrow')]
    assert {(e['path'],e['lfs']['oid']) for e in assets}=={(e['path'],e['sha256']) for e in census['rows']}
    with ThreadPoolExecutor(4) as pool:
        info=[r for shard in pool.map(lambda entry:index(entry,DEST,wanted),assets) for r in shard]
        assert sorted(r['id'] for r in info)==sorted(wanted)
        rows=[]
        for i,row in enumerate(pool.map(measure,info),1):
            rows.append(row)
            if i%8==0:
                print(i,flush=True)
    prev=json.loads((HERE.parent/'fieldstudy/fluid/observations.json').read_text())['control']
    for old in prev:
        r=next(r for r in rows if (r['re'],r['frequency'])==(old['re'],old['hz']))
        np.testing.assert_allclose([a['energy'] for a in r['segments']],[a['energy'] for a in old['intervals']],rtol=1e-14)
    (out/'piv.json').write_text(json.dumps(dict(revision=REV,rows=rows,choices=selections(rows),
        bytes=sum(s['bytes'] for r in rows for s in r['segments']),wall=perf_counter()-t,cpu=process_time()-cpu),indent=2)+'\n')


if __name__=='__main__':
    main()
