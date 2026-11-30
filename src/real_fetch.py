"""Pinned, size-limited downloads. Keep release hashes; old shard 72 excluded."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import requests
import time

def fetch(entry):
    base=Path('data/realpde')
    base.mkdir(parents=True,exist_ok=True)
    name=entry['rfilename']
    out=base / (name.split('/')[-2]+'-'+name.split('/')[-1])
    size=entry['size']
    want=entry['lfs']['sha256']
    if out.exists() and hashlib.file_digest(out.open('rb'),'sha256').hexdigest()==want:
        return
    url='https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/resolve/'+release['revision']+'/'+name
    tmp=out.with_suffix('.part')
    for attempt in range(3):
        try:
            # Unique URL avoids signed redirect caches. Verify release blob before promoting.
            with requests.get(url,params={'download':'true','ts':str(time.time_ns())},stream=True,timeout=(12,55)) as r:
                r.raise_for_status()
                h=hashlib.sha256()
                with tmp.open('wb') as f:
                    for chunk in r.iter_content(4*1024**2):
                        f.write(chunk)
                        h.update(chunk)
                        if f.tell()>size:raise ValueError('oversize')
            if h.hexdigest()!=want or tmp.stat().st_size!=size:raise ValueError('hash/size')
            tmp.rename(out)
            print(out,size,want,flush=True)
            return
        except Exception as e:
            print(name,attempt,type(e).__name__, str(e).split(' for url')[0][:130],flush=True)
    raise RuntimeError(name)
if __name__=='__main__':
    release=json.load(open('configs/real_index.json'))
    selected=[e for e in release['files'] if any(f'data-{i:05d}-of-{count:05d}.arrow' in e['rfilename'] for i,count in [(28,73),(44,73),(3,92),(90,92),(47,92)])]
    assert sum(e['size'] for e in selected)<6*1024**3
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(fetch,selected))
