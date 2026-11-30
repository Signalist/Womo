"""Fetch the single NASA PCoE public Randomized Battery Usage archive with an object identity check."""
from pathlib import Path
import hashlib
import json
import os
import zipfile
import requests
URL='https://phm-datasets.s3.amazonaws.com/NASA/11.+Randomized+Battery+Usage+Data+Set.zip'
ETAG='"8d5766832cc5c6d76c5f9a5926582889-63"'
SIZE=1065821095
ROOT=Path('data/nasa_rw')
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    out=ROOT/'NASA-RW.zip'
    if not out.exists():
        part=out.with_suffix('.part')
        with requests.get(URL,params={'download':'womo-obser-v2'},headers={'If-Match':ETAG},stream=True,timeout=(15,75)) as r:
            r.raise_for_status()
            if r.status_code!=200 or r.headers.get('ETag')!=ETAG:raise ValueError('wrong object or partial response')
            with part.open('wb') as f:
                for chunk in r.iter_content(4*1024**2):
                    f.write(chunk)
                    if f.tell()>SIZE:raise ValueError('oversize')
        if part.stat().st_size!=SIZE:raise ValueError('incomplete object')
        os.replace(part,out)
    with out.open('rb') as f:checksum=hashlib.file_digest(f,'sha256').hexdigest()
    with zipfile.ZipFile(out) as z:members=[dict(name=i.filename,bytes=i.file_size,crc32=hex(i.CRC)) for i in z.infolist() if not i.is_dir()]
    meta=dict(url=URL,etag=ETAG,bytes=SIZE,sha256=checksum,license='NASA catalog links to US government works terms',members=members)
    Path('results/extension/battery_release.json').write_text(json.dumps(meta,indent=2))
    print(checksum,[(x['name'],x['bytes']) for x in members[:12]],flush=True)
if __name__=='__main__':main()
