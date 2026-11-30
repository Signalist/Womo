"""Fetch the single NASA PCoE public Randomized Battery Usage archive with an object identity check."""
from pathlib import Path
import hashlib
import json
import os
from tempfile import TemporaryDirectory
import zipfile
import requests
URL='https://phm-datasets.s3.amazonaws.com/NASA/11.+Randomized+Battery+Usage+Data+Set.zip'
ETAG='"8d5766832cc5c6d76c5f9a5926582889-63"'
SIZE=1065821095
SHA256='c3743204a076fa7b2f488d6aa179b955d40cc3fe5c8e04ca3a5c7a565f73249e'
ROOT=Path('data/nasa_rw')
def validate(path):
    with path.open("rb") as stream:
        actual=hashlib.file_digest(stream,"sha256").hexdigest()
    if path.stat().st_size!=SIZE or actual!=SHA256:
        raise ValueError(f"archive identity mismatch: {path}")
    return actual

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    out=ROOT/"NASA-RW.zip"
    if out.exists():
        actual=validate(out)
    else:
        with TemporaryDirectory(dir=ROOT) as staging:
            part=Path(staging)/"NASA-RW.part"
            with requests.get(URL,params={"download":"randomized-battery-usage"},headers={"If-Match":ETAG},
                              stream=True,timeout=(15,75)) as response:
                response.raise_for_status()
                if response.status_code!=200 or response.headers.get("ETag")!=ETAG:
                    raise ValueError("unexpected object identity or partial response")
                with part.open("wb") as stream:
                    for chunk in response.iter_content(4*1024**2):
                        stream.write(chunk)
                        if stream.tell()>SIZE:
                            raise ValueError("received more bytes than the pinned archive")
            actual=validate(part)
            os.replace(part,out)
    with zipfile.ZipFile(out) as z:members=[dict(name=i.filename,bytes=i.file_size,crc32=hex(i.CRC)) for i in z.infolist() if not i.is_dir()]
    meta=dict(url=URL,etag=ETAG,bytes=SIZE,sha256=actual,license='NASA catalog links to US government works terms',members=members)
    Path('results/extension/battery_release.json').write_text(json.dumps(meta,indent=2))
    print(actual,[(x['name'],x['bytes']) for x in members[:12]],flush=True)
if __name__=='__main__':main()
