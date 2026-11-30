"""Read short native HDF5 trajectory windows with size-checked HTTP byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path

import h5py
import numpy as np

from wake_fetch import CONFIG, digest, fetch

ROOT = Path("data/well_buoyancy")
FIELDS = ("t0_fields/buoyancy", "t0_fields/pressure", "t1_fields/velocity")
RA = (6, 7, 8, 10)


class RemoteHDF5(io.RawIOBase):
    def __init__(self, entry):
        self.url, self.size = entry["url"], entry["size"]
        self.pos = 0
        self.blocks = {}
        self.received = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        block = 131072
        start = self.pos // block * block
        if n <= block and self.pos+n <= start+block:
            if start not in self.blocks:
                length = min(block, self.size-start)
                self.blocks[start] = fetch(self.url,length,(start,self.size))
                self.received += length
            data = self.blocks[start][self.pos-start:self.pos-start+n]
        else:
            data = fetch(self.url,n,(self.pos,self.size))
            self.received += n
        buffer[:n] = data
        self.pos += n
        return n


def arrays(file, i):
    b,p,v = [file[key][i,80:92] for key in FIELDS]
    return np.concatenate([b[...,None],p[...,None],v],axis=-1)


def prepare_file(entry):
    folder=ROOT/"clips"
    folder.mkdir(parents=True,exist_ok=True)
    final=folder/f"Ra1e{entry['log_ra']}.npz"
    def write_clip(stream):
        with h5py.File(stream, "r") as h:
            n, length, nx, ny = h[FIELDS[0]].shape
            assert length == 200 and (nx,ny)==(512,128)
            assert np.isclose(float(h["scalars/Rayleigh"][()]),10.**entry["log_ra"])
            assert float(h["scalars/Prandtl"][()])==1
            time=h["dimensions/time"][80:92]
            assert np.all(np.diff(time)>0)
            fields=np.stack([arrays(h,i) for i in range(n)])
            assert fields.shape==(n,12,nx,ny,4) and np.isfinite(fields).all()
            tmp=final.with_suffix(".part.npz")
            np.savez(tmp,fields=fields,time=time)
            tmp.replace(final)
    if final.exists():
        with np.load(final) as z:
            value=digest(z["fields"].tobytes())
        if value==entry.get("field_sha256"):
            return
    stream=RemoteHDF5(entry)
    write_clip(stream)
    with np.load(final) as z:
        arr=z["fields"]
        signature=digest(arr.tobytes())
        note=dict(log_ra=entry["log_ra"],shape=list(arr.shape),field_sha256=signature,
                  times=z["time"].tolist(),downloaded_bytes=stream.received)
    if "field_sha256" in entry and signature!=entry["field_sha256"]:
        raise ValueError("Unexpected field hash")
    print(json.dumps(note),flush=True)
    return note


def prepare():
    from wake_fetch import install_asset
    config=json.loads((CONFIG/"buoyancy_assets.json").read_text())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda a:install_asset(a,ROOT),config["assets"]))
        return list(pool.map(prepare_file,config["data"]))


if __name__=="__main__":
    prepare()
