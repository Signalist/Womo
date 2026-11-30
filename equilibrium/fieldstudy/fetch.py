"""Fetch pinned author-distributed volumes and verify their archived hashes."""
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import requests

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/'.cache'/'fieldstudy'
NASA='https://raw.githubusercontent.com/nasa/puma/65a05d7d693924590e8433f2f402c04c5031845c/'
NREL='https://raw.githubusercontent.com/NREL/MATBOX_Microstructure_analysis_toolbox/a45bd9625b99d86ffd83ab9047844b41c8ef409c/'
URLS={'steel.ang':'https://raw.githubusercontent.com/pyxem/orix-data/fd9d2fa9b771b60b63956a0001425be7c8a5f141/sdss_ferrite_austenite/sdss_ferrite_austenite.ang',
      'fiber.tif':NASA+'python/pumapy/data/200_fiberform.tif',
      'nmc.tif':NREL+quote('Data_example/From computed tomography/nmc-1-cal-blackisporepluscbd.tif'),
      'graphite.tif':NREL+quote('Data_example/From computed tomography/graphite-5-cal-blackisporepluscbd.tif'),
      'Berea.7z':'https://ndownloader.figshare.com/files/3216671'}


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    manifest=HERE/'sources.json'
    hashes=json.loads(manifest.read_text()) if manifest.exists() else {}
    records={}
    for name,url in URLS.items():
        p=CACHE/name
        if not p.exists():
            r=requests.get(url,timeout=(12,60))
            r.raise_for_status()
            if len(r.content)>35*1024**2:
                raise ValueError('volume exceeds individual size budget')
            tmp=p.with_suffix('.partial')
            tmp.write_bytes(r.content)
            if name in hashes and hashlib.sha256(r.content).hexdigest()!=hashes[name]['sha256']:
                raise ValueError(name+' download digest mismatch')
            tmp.replace(p)
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        if name in hashes and hashes[name]['sha256']!=h:
            raise ValueError(name+' digest mismatch')
        records[name]=dict(url=url,bytes=p.stat().st_size,sha256=h)
        print(name,records[name]['bytes'],h,flush=True)
    if not hashes:
        manifest.write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    main()
