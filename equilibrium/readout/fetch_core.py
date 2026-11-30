"""Retrieve and verify Ni's publicly deposited binary micro-CT scan, version 1."""
import hashlib
from pathlib import Path
import requests

CACHE = Path(__file__).resolve().parents[2] / ".cache/readout"
PREFIX = "https://data.mendeley.com/public-files/datasets/vp2yw9c7jj/files/"
FILES = [
    ("metadata.txt", "3b3a8173-472c-4dc6-92e3-8399a4003335", 872,
     "a5e471042a779631eefec7e41ac026e0258dcb48371740bbbfc1ef8cef95d354"),
    ("Bei.raw", "e136da74-6261-4bd8-b39a-5df1723e4ccf", 512000000,
     "fca587add843708b7267f75c56f2678d1400382466ae1e2af18dcaa471194ee3"),
]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, identifier, size, expected in FILES:
        path = CACHE / name
        if path.exists() and path.stat().st_size == size and digest(path) == expected:
            continue
        partial = path.with_suffix('.part')
        url = PREFIX + identifier + "/file_downloaded"
        with requests.get(url, stream=True, timeout=(20, 120)) as remote, partial.open('wb') as out:
            remote.raise_for_status()
            for chunk in remote.iter_content(2**20):
                out.write(chunk)
        if partial.stat().st_size != size or digest(partial) != expected:
            raise ValueError(f"Downloaded volume or metadata differs from the published digest: {name}")
        partial.replace(path)
        print(name, size, expected, flush=True)

if __name__ == '__main__':
    fetch()
