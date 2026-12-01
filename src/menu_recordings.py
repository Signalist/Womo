"""Resolve exact publisher byte ranges without acquiring future velocity labels."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np
import pyarrow as pa
import requests

from selection_data import CONFIG, DATASET, META, fetch, read, record_id

MENU = (0.6, 0.9, 1.2)
MANIFEST = CONFIG/"new_menu_windows.json"
BASE = Path("data/new_menus")


def index_shard(entry, fsi_ids=None):
    path, size = entry["rfilename"], entry["size"]
    memory = mmap.mmap(-1, size)
    buf = pa.py_buffer(memory)
    stream = pa.BufferReader(buf)
    pages = {}

    def get(start, count):
        page = start//8192*8192
        if start+count <= page+8192:
            if page not in pages:
                pages[page] = fetch(DATASET+path, min(8192,size-page), (page,size))
            return pages[page][start-page:start-page+count]
        return fetch(DATASET+path, count, (start,size))

    def populate(start):
        block = get(start, min(4096,size-start))
        memory[start:start+len(block)] = block

    populate(0)
    schema = pa.ipc.read_schema(stream)
    rows = []
    while stream.tell()<size-8:
        populate(stream.tell())
        batch = pa.ipc.read_record_batch(pa.ipc.read_message(stream),schema)
        def value(key, i):
            c = batch.column(key)
            base = c.buffers()[1].address-buf.address
            return int.from_bytes(get(base+4*(i+c.offset),4),"little")

        def span(key, i):
            c = batch.column(key)
            start, end = value(key,i), value(key,i+1)
            return c.buffers()[2].address-buf.address+start,end-start

        for i in range(len(batch)):
            sim = get(*span("sim_id",i)).decode()
            re,f = (int(sim.split("_")[0]),float(sim.split("_")[1])) if fsi_ids is not None else record_id(sim)
            if fsi_ids is not None and sim not in fsi_ids:
                continue
            if fsi_ids is None and f not in MENU:
                continue
            t,h,w = (value(k,i) for k in ("shape_t","shape_h","shape_w"))
            if fsi_ids is None:
                assert (h,w)==(64,128) and t>=3265
            origins = {}
            for key in ("u","v"):
                origins[key+"_origin"],length = span(key,i)
                assert length==t*h*w*4
            clock = np.frombuffer(get(*span("t",i)),dtype="<f8")
            if fsi_ids is not None:
                assert len(clock)==t and t>=1540 and np.all(np.diff(clock)>0)
                rows.append(dict(sim=sim,re=re,split=fsi_ids[sim],shape=[40,h,w],start=1500,
                                 file=path,file_size=size,shard_sha256=entry["lfs"]["sha256"],
                                 t0=clock[1500],t1=clock[1539],**origins))
                continue
            assert len(clock)==t and np.allclose(np.diff(clock),.005,rtol=0,atol=1e-8)
            for j,(stage,start) in enumerate((("cal",250),("test",2250))):
                refresh,audit = np.random.default_rng([74031,re,j]).choice(16,2,replace=False)
                rows.append(dict(sim=sim,re=re,frequency=f,split=stage,start=start,phase=int(refresh),
                                 audit=int(audit),first_target_time=clock[start+15],last_target_time=clock[start+1014],
                                 file=path,file_size=size,shard_sha256=entry["lfs"]["sha256"],**origins))
    return rows


def index():
    revision = DATASET.rstrip("/").split("/")[-1]
    if (META/"dataset.json").exists():
        repo = read(META/"dataset.json")
    else:
        r = requests.get("https://huggingface.co/api/datasets/AI4Science-WestlakeU/RealPDEBench/revision/"+revision,
                         params={"blobs":"true"},timeout=60)
        r.raise_for_status()
        repo = r.json()
    assert repo["sha"]==revision
    shards = [e for e in repo["siblings"] if e["rfilename"].startswith("controlled_cylinder/hf_dataset/real/data-")]
    with ThreadPoolExecutor(8) as pool:
        rows = sorted((r for group in pool.map(index_shard,shards) for r in group),key=lambda r:(r["split"],r["re"],r["frequency"]))
    previous = {r["sim"] for r in read(CONFIG/"controlled_cylinder_selection_windows.json")}
    assert len(rows)==60 and len({r["sim"] for r in rows})==30 and not previous.intersection(r["sim"] for r in rows)
    encoded = json.dumps(rows,indent=2)+"\n"
    if MANIFEST.exists() and encoded!=MANIFEST.read_text():
        raise ValueError("Publisher manifest changed")
    MANIFEST.write_text(encoded)


def velocity(r,key,offset,n):
    BASE.mkdir(parents=True,exist_ok=True)
    start = r["start"]+offset
    file = BASE/f"{r['sim'][:-3]}-{key}-{start}-{n}.bin"
    stride = 64*128*4
    if not file.exists():
        data = fetch(DATASET+r["file"],stride*n,(r[key+"_origin"]+stride*start,r["file_size"]))
        tmp = file.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(file)
    raw = file.read_bytes()
    assert len(raw)==stride*n
    return np.frombuffer(raw,"<f4").reshape(n,64,128), hashlib.sha256(raw).hexdigest()


if __name__=="__main__":
    index()
