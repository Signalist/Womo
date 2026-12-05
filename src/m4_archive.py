"""Retrieve the organizers' pinned M4 files and decode the submitted interval tables."""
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


if __name__=='__main__':
    hashes=fetch_all()
    print('Verified',len(hashes),'publisher files',flush=True)
