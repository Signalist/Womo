"""Build the reproducible range manifest from Arrow metadata and the official test indices."""
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
from pathlib import Path

import numpy as np
import pyarrow as pa

from wake_fetch import CONFIG, DATASET, ROOT, clip_path, digest, fetch

SOURCE = Path("cache/icml/fluid-upstream")
INDEX = Path("configs/real_index.json")


def scan(entry, wanted):
    path, size = entry["rfilename"], entry["size"]
    url = DATASET + path
    # PyArrow reads the genuine stream metadata. Anonymous virtual memory is populated
    # only for the requested bytes, never used to estimate the physical field.
    mem = mmap.mmap(-1, size)
    buf = pa.py_buffer(mem)
    stream = pa.BufferReader(buf)
    def load(start, count):
        data = fetch(url, count, (start, size))
        mem[start:start+count] = data
        return data
    load(0, min(8192, size))
    schema = pa.ipc.read_schema(stream)
    found = []
    while stream.tell() < size - 8:
        pos = stream.tell()
        if pos > 8192:
            load(pos, min(8192, size-pos))
        msg = pa.ipc.read_message(stream)
        batch = pa.ipc.read_record_batch(msg, schema)
        for row, sim in enumerate(batch.column("sim_id").to_pylist()):
            if sim not in wanted:
                continue
            def location(b):
                return b.address - buf.address
            def scalar(name):
                c = batch.column(name)
                off = location(c.buffers()[1]) + (c.offset + row)*4
                return int(np.frombuffer(load(off, 4), "<i4")[0])
            def bounds(name):
                c = batch.column(name)
                off = location(c.buffers()[1]) + (c.offset + row)*4
                lo, hi = np.frombuffer(load(off, 8), "<i4").astype(int)
                return location(c.buffers()[2])+int(lo), int(hi-lo)
            n,h,w = [scalar(k) for k in ("shape_t","shape_h","shape_w")]
            assert (n,h,w) == (3990,64,128)
            off, length = bounds("t")
            t = np.frombuffer(load(off, length), "<f8")
            dt = float(np.median(np.diff(t)))
            assert len(t)==n and np.allclose(np.diff(t), dt) and dt>0
            offsets = {k:bounds(k) for k in ("u","v")}
            assert all(length==n*h*w*4 for _,length in offsets.values())
            split, starts = wanted[sim]
            case = dict(re=int(sim.split(".")[0]), stratum=split, file=path, file_size=size,
                        lfs_sha256=entry["lfs"]["sha256"], shape=[n,h,w], dt=dt, clips=[])
            for start in starts:
                clip = dict(start=start, first_time=float(t[start]), final_time=float(t[start+39]))
                values = []
                for k in ("u","v"):
                    at = offsets[k][0] + start*h*w*4
                    count = 40*h*w*4
                    data = fetch(url, count, (at, size))
                    clip[k] = dict(offset=at,size=count,sha256=digest(data))
                    values.append(np.frombuffer(data,"<f4").reshape(40,h,w))
                dest = clip_path(case,start)
                dest.parent.mkdir(parents=True,exist_ok=True)
                np.save(dest,np.stack(values,axis=-1))
                case["clips"].append(clip)
            found.append(case)
            print(path.split("/")[-1],sim,starts,flush=True)
    return found


def main():
    index = json.loads((SOURCE/"test_index_real.json").read_text())
    wanted = {}
    for split in ("in_dist","out_dist"):
        ids = json.loads((SOURCE/f"{split}_test_params_real.json").read_text())
        assert len(ids)==10
        for sim in ids:
            all_starts=sorted({x["time_id"] for x in index if x["sim_id"]==sim})
            selected=[all_starts[i] for i in (0,len(all_starts)//2,-1)]
            assert min(np.diff(selected))>=40 and selected[-1]+40<=3990
            wanted[sim]=split,selected
    assert len(wanted)==20 and not ({"4687.h5","6656.h5"} & wanted.keys())
    entries=[e for e in json.loads(INDEX.read_text())["files"] if "/real/data-" in e["rfilename"]]
    with ThreadPoolExecutor(8) as pool:
        found=[c for cases in pool.map(lambda e:scan(e,wanted),entries) for c in cases]
    assert len(found)==20 and {f"{c['re']}.h5" for c in found}==wanted.keys()
    (CONFIG/"wake_windows.json").write_text(json.dumps(sorted(found,key=lambda c:c["re"]),indent=2)+"\n")


if __name__=="__main__":
    main()
