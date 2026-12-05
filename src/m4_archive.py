"""Retrieve the organizers' pinned M4 files and decode the submitted interval tables."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/icml/m4_verification.json'
DATA = ROOT/'data/m4_verification'
OUT = ROOT/'results/icml'


def fetch(entry, manifest):
    name = entry['path']
    path = DATA/name
    def valid(raw):
        return len(raw)==entry['bytes'] and sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==entry['git_blob_sha1']
    if path.is_file():
        raw = path.read_bytes()
        if not valid(raw):
            raise ValueError(f'Unexpected cached M4 file {name}')
        return name,sha256(raw).hexdigest()
    url = f"https://raw.githubusercontent.com/{manifest['repository']}/{manifest['revision']}/{quote(name)}"
    for attempt in range(4):
        try:
            with urlopen(url, timeout=150) as response:
                raw = response.read()
            if not valid(raw):
                raise ValueError(f'M4 source differs from pinned blob {name}')
            break
        except (OSError,ValueError):
            if attempt==3:
                raise
            sleep(2**attempt)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return name,sha256(raw).hexdigest()


def fetch_all():
    manifest = json.loads(CONFIG.read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(pool.map(lambda e:fetch(e,manifest),manifest['files']))
    return hashes


def organizer_scores():
    from xml.etree import ElementTree
    from zipfile import ZipFile

    with ZipFile(DATA/'Evaluation and Ranks.xlsx') as z:
        strings = [''.join(t.text or '' for t in s.findall('.//{*}t'))
                   for s in ElementTree.fromstring(z.read('xl/sharedStrings.xml'))]
        root = ElementTree.fromstring(z.read('xl/worksheets/sheet7.xml'))
        rows = {}
        for row in root.findall('.//{*}row'):
            cells = {}
            for cell in row.findall('{*}c'):
                value = cell.findtext('{*}v')
                if value is not None:
                    column = cell.get('r').rstrip('0123456789')
                    cells[column] = strings[int(value)] if cell.get('t')=='s' else value
            if row.get('r')=='2':
                assert cells['T']=='General Rank (MSIS)' and cells['K']=='Total'
            if 3<=int(row.get('r'))<=25:
                code = cells['A']
                name = code.zfill(3) if code.isdigit() else code
                rows[name]=dict(msis=float(cells['K']), rank=int(cells['T']),
                                by_frequency=[float(cells[c]) for c in 'EFGHIJ'])
    return rows


FREQUENCIES = ('Yearly','Quarterly','Monthly','Weekly','Daily','Hourly')
CACHE = ROOT/'cache/icml/m4-verification'


def public_data():
    import csv
    import numpy as np
    import pandas as pd

    info = pd.read_csv(DATA/'Dataset/M4-info.csv').set_index('M4id')
    groups = [info.loc[info.SP==f].sort_index(key=lambda s:s.str[1:].astype(int)) for f in FREQUENCIES]
    meta = pd.concat(groups)
    assert len(meta)==100000 and meta.index.is_unique
    scales = {}
    for freq,group in zip(FREQUENCIES,groups,strict=True):
        lag = int(group.Frequency.iloc[0])
        with (DATA/f'Dataset/Train/{freq}-train.csv').open(newline='') as stream:
            rows=csv.reader(stream)
            next(rows)
            for key,*row in rows:
                values=np.array([float(x) for x in row if x and x!='NA'])
                scales[key]=np.abs(values[lag:]-values[:-lag]).mean()
    meta['scale']=[scales[k] for k in meta.index]
    assert np.isfinite(meta.scale).all() and (meta.scale>0).all()
    return meta


def actual_panels(meta):
    import numpy as np
    import pandas as pd

    blocks=[]
    for group in FREQUENCIES:
        ids=meta.loc[meta.SP==group].index
        frame=pd.read_csv(DATA/f'Dataset/Test/{group}-test.csv',index_col=0)
        assert set(frame.index)==set(ids)
        blocks.append(frame.loc[ids].to_numpy(dtype=float).ravel())
    result=np.concatenate(blocks)
    assert len(result)==meta.Horizon.sum() and np.isfinite(result).all()
    return result


def read_endpoints(path, member, meta):
    import numpy as np
    import pandas as pd
    import subprocess

    with subprocess.Popen(['unrar','p','-inul',str(path),member],stdout=subprocess.PIPE) as proc:
        frame=pd.read_csv(proc.stdout,index_col=0,skipinitialspace=True,low_memory=False)
        if proc.wait()!=0:
            raise ValueError(f'Could not extract {member}')
    frame.index=frame.index.astype(str).str.strip()
    if not frame.index.is_unique:
        raise ValueError(f'Duplicate series in {member}')
    missing=meta.index.difference(frame.index)
    if len(missing):
        raise ValueError(f'{member} is missing {len(missing)} series including {missing[:3].tolist()}')
    flat=[]
    for freq in FREQUENCIES:
        rows=meta[meta.SP==freq]
        h=int(rows.Horizon.iloc[0])
        data=frame.loc[rows.index].iloc[:,:h].to_numpy(dtype=float)
        flat.append(data.ravel())
    return np.concatenate(flat)


def prepare():
    import numpy as np
    import subprocess
    hashes=fetch_all()
    meta=public_data()
    CACHE.mkdir(exist_ok=True,parents=True)
    meta.to_csv(CACHE/'series.csv')
    np.save(CACHE/'outcomes.npy',actual_panels(meta))
    records=[]
    for file in sorted((DATA/'Prediction Intervals').glob('*.rar')):
        code=file.stem.split('-')[-1]
        members=subprocess.check_output(['unrar','lb',str(file)],text=True).splitlines()
        arrays=[]
        for side in ('lower','upper'):
            member,=[v for v in members if Path(v).name.lower().startswith(side) and v.lower().endswith('.csv')]
            arrays.append(read_endpoints(file,member,meta))
        lo,hi=arrays
        records.append(dict(method=code,nonfinite=int((~(np.isfinite(lo)&np.isfinite(hi))).sum()),
                            inverted=int((lo>hi).sum())))
        np.save(CACHE/f'{code}.npy',np.stack(arrays))
        print(code,records[-1],flush=True)
    manifest=dict(source_sha256=hashes,series=len(meta),targets=int(meta.Horizon.sum()),endpoints=records)
    (CACHE/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true',help='Also decode the pinned forecasts and outcomes')
    if parser.parse_args().prepare:
        prepare()
    else:
        hashes=fetch_all()
        print('Verified',len(hashes),'publisher files',flush=True)
