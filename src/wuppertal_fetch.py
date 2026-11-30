"""Fetch two preselected archives from the versioned Wuppertal HPPC release."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import requests

ROOT = Path("data/wuppertal")
FILES = {"Batch1.7z": (493050000,"dab5ffcec8f50bf53a1d67bc703c1699"),
         "Batch19Batch50.7z": (312899281,"8942c4aa8412c6789f0502c29423daf8"),
         "Batch_List.xlsx": (40428,"b033dabd44b14d3ed1d09c10a6d0da7f")}

def fetch(name):
    size,digest=FILES[name]
    final=ROOT/name
    def check(path):
        with path.open("rb") as f: actual=hashlib.file_digest(f,"md5").hexdigest()
        if path.stat().st_size!=size or actual!=digest:raise ValueError("source identity mismatch: "+name)
    if final.exists():
        check(final)
        return
    with TemporaryDirectory(dir=ROOT) as folder:
        temp=Path(folder)/name
        url="https://zenodo.org/records/10891871/files/"+name
        with requests.get(url,params={"download":1},stream=True,timeout=(20,90)) as resp:
            resp.raise_for_status()
            with temp.open("wb") as f:
                for chunk in resp.iter_content(2**20):
                    f.write(chunk)
                    if f.tell()>size:raise ValueError("oversized source")
        check(temp)
        os.replace(temp,final)
    print(name,size,flush=True)

if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(fetch,FILES))
