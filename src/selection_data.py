"""Resolve the frozen measured-flow panels and acquire only their velocity windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
from pathlib import Path
import numpy as np
from wake_fetch import fetch,digest,install_asset,CONFIG,DATASET

ROOT=Path("data/prospective_flow")
META=Path("cache/icml/selection-meta")
SCENES=("foil","controlled_cylinder")
BLOCK={"foil":20,"controlled_cylinder":10}
SUB={"foil":2,"controlled_cylinder":1}
CODE="469217ee515097e9519ece925075b325d605724e"
WEIGHTS="58898901ae1c557f810767b03b7bf5004f6ead63"


def read(p): return json.loads(p.read_text())
def record_id(name): return int(name.split("_")[0]),float(name.split("_")[1].removesuffix(".h5"))
def clip_path(scene,sim,start):return ROOT/scene/"clips"/f"{sim[:-3]}-{start}.npy"


def panel(scene):
    stem=lambda name:read(META/f"{scene}-{name}.json")
    hold=set(stem("in_dist_test_params_real")) | set(stem("out_dist_test_params_real"))
    remain=set(stem("remain_params_real"))
    assert not hold & remain
    table={}
    for mode in ("val","test"):
        groups={}
        for e in stem(mode):groups.setdefault(e["sim_id"],set()).add(e["time_id"])
        table[mode]={k:sorted(g) for k,g in groups.items()}
    def choose(sim,phase,which):
        starts=table["val" if phase=="cal" else "test"][sim]
        if scene=="controlled_cylinder" and phase=="test":
            starts=[v for v in starts if v>=1995 and v>=table["val"][sim][0]+2*BLOCK[scene]]
        vals=[starts[j if j!="mid" else len(starts)//2] for j in which]
        assert all(b>=a+2*BLOCK[scene] for a,b in zip(vals,vals[1:]))
        return [(phase,i,x) for i,x in enumerate(vals)]
    groups={}
    for sim in sorted(hold|remain):groups.setdefault(record_id(sim)[0],[]).append(sim)
    jobs={}
    if scene=="foil":
        seen_re={record_id(s)[0] for s in hold}
        dev=[s for re,ls in groups.items() if re not in seen_re for s in sorted(ls,key=record_id)[::len(ls)-1]]
        assert len(dev)==12 and len(hold)==20
        for s in dev:jobs[s]=choose(s,"cal",[0,-1])
        for s in sorted(hold):jobs[s]=choose(s,"test",[0,-1])
    else:
        common=sorted(set.intersection(*[{record_id(s)[1] for s in sims} for sims in groups.values()]))
        for re,sims in groups.items():
            pool=common if len(common)>=3 else sorted(record_id(s)[1] for s in sims)
            for f in [pool[0],pool[len(pool)//2],pool[-1]]:
                s=next(s for s in sims if record_id(s)[1]==f)
                jobs[s]=choose(s,"cal",[0])+choose(s,"test",[0,"mid",-1])
    return jobs


def scan(job):
    import pyarrow as pa
    entry,jobs=job
    path,size=entry["rfilename"],entry["size"]
    scene=path.split("/")[0]
    mem=mmap.mmap(-1,size)
    buf=pa.py_buffer(mem)
    stream=pa.BufferReader(buf)
    def load(offset,count):
        data=fetch(DATASET+path,count,(offset,size))
        mem[offset:offset+count]=data
        return data
    load(0,min(8192,size))
    schema=pa.ipc.read_schema(stream)
    records=[]
    while stream.tell()<size-8:
        pos=stream.tell()
        if pos>=8192:load(pos,min(8192,size-pos))
        batch=pa.ipc.read_record_batch(pa.ipc.read_message(stream),schema)
        def address(b):return b.address-buf.address
        # Populate strings explicitly (multi-row Arrow streams may place data after other columns).
        ids=batch.column("sim_id")
        off=address(ids.buffers()[1]); n=len(ids)
        offsets=np.frombuffer(load(off,(n+1)*4),"<i4")
        text=load(address(ids.buffers()[2])+int(offsets[0]),int(offsets[-1]-offsets[0]))
        sims=[text[a-offsets[0]:b-offsets[0]].decode() for a,b in zip(offsets,offsets[1:])]
        for row,sim in enumerate(sims):
            if sim not in jobs:continue
            def scalar(k):
                c=batch.column(k)
                return int(np.frombuffer(load(address(c.buffers()[1])+4*(row+c.offset),4),"<i4")[0])
            def span(k):
                c=batch.column(k)
                a,b=np.frombuffer(load(address(c.buffers()[1])+4*(row+c.offset),8),"<i4").astype(int)
                return address(c.buffers()[2])+a,b-a
            t,h,w=[scalar(k) for k in ("shape_t","shape_h","shape_w")]
            t_at,t_len=span("t")
            clock=np.frombuffer(load(int(t_at),int(t_len)),"<f8")
            assert len(clock)==t and np.all(np.diff(clock)>0)
            fields=[span(k) for k in ("u","v")]
            assert all(n==4*t*h*w for _,n in fields)
            for phase,i,start in jobs[sim]:
                n=2*BLOCK[scene]
                assert start+n<=t
                record=dict(scene=scene,sim=sim,phase=phase,window=i,start=start,shape=[n,h,w],
                            time_start=float(clock[start]),time_end=float(clock[start+n-1]),file=path,
                            file_size=size,shard_sha256=entry["lfs"]["sha256"])
                components=[]
                for channel,(origin,length) in zip(("u","v"),fields):
                    at=int(origin)+4*start*h*w
                    raw=fetch(DATASET+path,4*n*h*w,(at,size))
                    record[channel]=dict(offset=at,size=len(raw),sha256=digest(raw))
                    components.append(np.frombuffer(raw,"<f4").reshape(n,h,w))
                dest=clip_path(scene,sim,start)
                dest.parent.mkdir(exist_ok=True,parents=True)
                np.save(dest,np.stack(components,-1))
                records.append(record)
    return records


def prepare_one(record):
    dest=clip_path(record["scene"],record["sim"],record["start"])
    if dest.exists():
        arr=np.load(dest,mmap_mode="r")
        if list(arr.shape)==record["shape"]+[2] and all(digest(arr[...,i].tobytes())==record[k]["sha256"] for i,k in enumerate(("u","v"))):return
    fields=[]
    for k in ("u","v"):
        f=record[k]
        b=fetch(DATASET+record["file"],f["size"],(f["offset"],record["file_size"]))
        assert digest(b)==f["sha256"]
        fields.append(np.frombuffer(b,"<f4").reshape(record["shape"]))
    dest.parent.mkdir(exist_ok=True,parents=True)
    temp=dest.with_suffix(".part.npy")
    np.save(temp,np.stack(fields,-1));temp.replace(dest)


def prepare_metadata(scene):
    import requests
    META.mkdir(parents=True,exist_ok=True)
    for name in ("val","test","in_dist_test_params_real","out_dist_test_params_real","remain_params_real"):
        filename=f"hf_dataset/{name}_index_real.json" if name in ("val","test") else name+".json"
        entry=next(a for a in read(CONFIG/"selection_assets.json") if a["local"]==f"{scene}/{filename}")
        install_asset(entry,ROOT)
        (META/f"{scene}-{name}.json").write_bytes((ROOT/entry["local"]).read_bytes())
    revision=DATASET.rstrip("/").split("/")[-1]
    folder=META/"dataset.json"
    if not folder.exists() or read(folder)["sha"]!=revision:
        url="https://huggingface.co/api/datasets/AI4Science-WestlakeU/RealPDEBench/revision/"+revision
        response=requests.get(url,params={"blobs":"true"},timeout=45)
        response.raise_for_status()
        assert response.json()["sha"]==revision
        folder.write_bytes(response.content)


def index(scene):
    prepare_metadata(scene)
    jobs=panel(scene)
    entries=[e for e in read(META/"dataset.json")["siblings"] if e["rfilename"].startswith(scene+"/hf_dataset/real/data-")]
    with ThreadPoolExecutor(7) as pool:
        records=[r for group in pool.map(scan,[(e,jobs) for e in entries]) for r in group]
    assert len(records)==sum(map(len,jobs.values())) and {r["sim"] for r in records}==jobs.keys()
    path=CONFIG/f"{scene}_selection_windows.json"
    path.write_text(json.dumps(sorted(records,key=lambda r:(r["phase"],r["sim"],r["start"])),indent=2)+"\n")
    print(scene,len(records),sorted({tuple(r["shape"]) for r in records}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["index","fetch"]);p.add_argument("scene",choices=SCENES)
    args=p.parse_args()
    if args.mode=="index":index(args.scene)
    else:
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda a:install_asset(a,ROOT),[a for a in read(CONFIG/"selection_assets.json") if a["local"].split("/")[0] in ("upstream",args.scene)]))
            list(pool.map(prepare_one,read(CONFIG/f"{args.scene}_selection_windows.json")))
