"""Fetch the nine pinned Figshare v1 archives. Extract only named binary image files."""
import hashlib
import io
import re
import zipfile
import numpy as np
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/'.cache/multirock'
def digest(path,algorithm):
    with path.open('rb') as f:
        return hashlib.file_digest(f,algorithm).hexdigest()

def fetch(source):
    f,=source['files']
    arc=CACHE/f['name']
    if not arc.exists() or digest(arc,'md5')!=f['computed_md5']:
        with requests.get(f['download_url'],stream=True,timeout=60) as r:
            r.raise_for_status()
            partial=arc.with_suffix('.part')
            with partial.open('wb') as out:
                for chunk in r.iter_content(1024*1024):
                    out.write(chunk)
        assert partial.stat().st_size==f['size'] and digest(partial,'md5')==f['computed_md5']
        partial.replace(arc)
    return arc

def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    sources=json.loads((HERE/'sources.json').read_text())
    with ThreadPoolExecutor(3) as pool:
        archives=list(pool.map(fetch,sources))
    infos = []
    for arc in archives:
        stem = arc.stem
        def extract(name):
            return subprocess.check_output(['7z','x','-so',str(arc),name])
        header = extract(stem+'.nhdr').decode('utf-8')
        size = list(map(int,re.search(r'^sizes:\s*(.+)$',header,re.M)[1].split()))
        pitch = float(re.search(r'space directions:\s*\(([.0-9]+),',header)[1])
        assert len(set(size))==1 and 'type: uchar' in header and 'encoding: raw' in header
        packed = zipfile.ZipFile(io.BytesIO(extract(stem+'_NetworkAndResults.zip')))
        summaries = [k for k in packed.namelist() if k.lower().endswith('.txt') and 'result' in k.lower()]
        name, = summaries
        summary = packed.read(name).decode('latin-1')
        porosity = float(re.search(r'porosity[^0-9\n]*([0-9.]+)',summary,re.I)[1])/100
        raw_file = CACHE/(stem+'.raw')
        partial = raw_file.with_suffix('.raw.part')
        with partial.open('wb') as out:
            subprocess.run(['7z','x','-so',str(arc),stem+'.raw'],stdout=out,check=True)
        assert partial.stat().st_size==np.prod(size)
        partial.replace(raw_file)
        raw = np.memmap(raw_file,mode='r',dtype='u1')
        frequencies = np.bincount(raw,minlength=2)/len(raw)
        labels = np.flatnonzero(frequencies)
        matching = [int(j) for j in labels if abs(frequencies[j]-porosity)<.01]
        assert len(labels)==2 and len(matching)==1,(stem,frequencies[labels],porosity)
        pore = matching[0]
        infos.append(dict(id=stem,shape_zyx=size[::-1],pitch_um=pitch,raw_sha256=digest(raw_file,'sha256'),
                          source_porosity=porosity,voxel_porosity=float(frequencies[pore]),pore=pore,
                          solid=int(next(j for j in labels if j!=pore))))
    (HERE/'images.json').write_text(json.dumps(infos,indent=2)+'\n')
    print([(info['id'],info['pore'],info['pitch_um']) for info in infos])

if __name__=='__main__':
    main()
