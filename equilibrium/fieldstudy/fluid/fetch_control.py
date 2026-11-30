"""Read official real v-component ranges for preselected experimental controls."""
from concurrent.futures import ThreadPoolExecutor
import mmap
import sys
import requests
import pyarrow as pa
import numpy as np
from inputs import CACHE,HERE,OBSER,REV,digest
import json
sys.path.append(str(OBSER/'src'))
from wake_fetch import fetch  # read-only, validates HTTP Content-Range and length

BASE=f'https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/resolve/{REV}/'
SELECT=[(1781,.6),(1781,1.),(1781,1.3),(8062,.7),(8062,1.),(8062,1.1),(9843,.5),(9843,1.1),(9843,1.2)]
WANTED={f'{re}_{f:.1f}.h5':(re,f) for re,f in SELECT}


def index(entry, cache=CACHE, wanted=WANTED):
    dest=cache/(entry['path'].split('/')[-1]+'.json')
    if dest.exists():return json.loads(dest.read_text())
    url=BASE+entry['path']
    size=entry['size']
    mem=mmap.mmap(-1,size)
    buf=pa.py_buffer(mem)
    reader=pa.BufferReader(buf)
    def load(start,count):
        b=fetch(url,count,(start,size))
        mem[start:start+count]=b
        return b
    load(0,min(8192,size))
    schema=pa.ipc.read_schema(reader)
    out=[]
    while reader.tell()<size-8:
        p=reader.tell()
        if p>=8192:load(p,min(8192,size-p))
        batch=pa.ipc.read_record_batch(pa.ipc.read_message(reader),schema)
        for row,sim in enumerate(batch.column('sim_id').to_pylist()):
            if sim not in wanted:continue
            def offset(b):return b.address-buf.address
            def scalar(name):
                c=batch.column(name)
                return int(np.frombuffer(load(offset(c.buffers()[1])+4*(c.offset+row),4),'<i4')[0])
            def binary(name):
                c=batch.column(name)
                a,b=np.frombuffer(load(offset(c.buffers()[1])+4*(c.offset+row),8),'<i4').astype(int)
                return int(offset(c.buffers()[2])+a),int(b-a)
            shape=tuple(scalar(s) for s in ('shape_t','shape_h','shape_w'))
            start,length=binary('v')
            assert length==4*np.prod(shape) and shape[0]>=3600
            at,k=binary('t')
            times=np.frombuffer(load(at,k),'<f8')
            dt=float(np.median(np.diff(times)))
            assert np.allclose(np.diff(times),dt) and dt>0
            out.append(dict(id=sim,re=wanted[sim][0],frequency=wanted[sim][1],file=entry['path'],
                            lfs=entry['lfs']['oid'],file_bytes=size,v_offset=start,shape=shape,
                            dt=dt,t0=float(times[0]),time_sha256=digest(times.tobytes())))
    dest.write_text(json.dumps(out))
    return out


def download(row):
    n,h,w=row['shape']
    row['segments']=[]
    for st in (800,2800):
        length=800*h*w*4
        pos=row['v_offset']+st*h*w*4
        dest=CACHE/f"{row['id']}_{st}.f32"
        if not dest.exists():
            b=fetch(BASE+row['file'],length,(pos,row['file_bytes']))
            tmp=dest.with_suffix('.tmp')
            tmp.write_bytes(b)
            tmp.replace(dest)
        assert dest.stat().st_size==length
        row['segments'].append(dict(start=st,offset=pos,bytes=length,sha256=digest(dest.read_bytes()),local=dest.name))
    print(row['id'],flush=True)
    return row


def main():
    path=HERE/'controlled_sources.json'
    CACHE.mkdir(parents=True,exist_ok=True)
    if path.exists():
        rows=json.loads(path.read_text())
        for r in rows:
            for seg in r['segments']:
                dest=CACHE/seg['local']
                if not dest.exists():
                    dest.write_bytes(fetch(BASE+r['file'],seg['bytes'],(seg['offset'],r['file_bytes'])))
                assert digest(dest.read_bytes())==seg['sha256']
        return
    url=f'https://huggingface.co/api/datasets/AI4Science-WestlakeU/RealPDEBench/tree/{REV}/controlled_cylinder/hf_dataset/real'
    entries=requests.get(url,timeout=20)
    entries.raise_for_status()
    with ThreadPoolExecutor(6) as pool:
        rows=[r for found in pool.map(index,[e for e in entries.json() if e['path'].endswith('.arrow')]) for r in found]
    assert sorted(x['id'] for x in rows)==sorted(WANTED),rows
    with ThreadPoolExecutor(3) as pool:rows=list(pool.map(download,rows))
    path.write_text(json.dumps(sorted(rows,key=lambda r:(r['re'],r['frequency'])),indent=2)+'\n')


if __name__=='__main__':main()
