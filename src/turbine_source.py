"""Obtain individual wind-tunnel records from the pinned publisher ZIP64 archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import struct
import time
import zlib

import requests

from cook_source import byte_range

URL = "https://zenodo.org/api/records/18743431/files/UnsteadyWindDir.zip/content"
SIZE = 73380709533
DATA = Path("data/packet_value/turbine")
MANIFEST = Path("configs/icml/turbine_members.json")
STAGES = {
    "fit": (1, 2, 10, 11),
    "pilot": (3, 4, 12, 13),
    "test": (5, 6, 7, 8, 9, 14, 15, 16, 17, 18),
}


def check(path, spec):
    if not path.exists() or path.stat().st_size != spec["size"]:
        return None
    digest = hashlib.sha256()
    crc = 0
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(2**20), b""):
            digest.update(chunk)
            crc = zlib.crc32(chunk, crc)
    if crc == spec["crc"]:
        return digest.hexdigest()
    return None


def download_record(spec):
    out = DATA / spec["name"]
    digest = check(out, spec)
    if digest:
        return out.name, digest
    if spec["method"] != 8:
        raise ValueError(f"Expected deflate compression for {spec['name']}")
    offset = spec["offset"]
    first, size = byte_range(URL, offset, offset + 29)
    if size != SIZE or first[:4] != b"PK\x03\x04":
        raise ValueError("Archive local entry header changed")
    name, extra = struct.unpack_from("<HH", first, 26)
    start = offset + 30 + name + extra

    target = out.with_suffix(".part")
    decompress = zlib.decompressobj(-15)
    stop = start + spec["compressed"]
    with target.open("wb") as destination:
        for low in range(start, stop, 64 * 2**20):
            high = min(stop, low + 64 * 2**20) - 1
            interval = f"{low}-{high}"
            # Keep each transfer bounded and retry request failures before
            # passing any bytes from that interval to the deflate decoder.
            for retry in range(4):
                try:
                    chunk, archive_size = byte_range(URL, low, high)
                    if archive_size != SIZE:
                        raise ValueError("Archive length changed")
                    break
                except (requests.RequestException, OSError) as error:
                    if retry == 3:
                        raise RuntimeError(
                            f"Could not download {spec['name']} {interval}"
                        ) from error
                    time.sleep((retry + 1) * 2)
            destination.write(decompress.decompress(chunk))
        destination.write(decompress.flush())
    digest = check(target, spec)
    if not decompress.eof or not digest:
        raise ValueError(f"Invalid member checksum {spec['name']}")
    target.replace(out)
    print(out.name, digest, flush=True)
    return out.name, digest


def fetch(ids, workers=5):
    DATA.mkdir(parents=True, exist_ok=True)
    wanted = {f"DATA_test_{i}.nc" for i in ids}
    specs = [x for x in json.loads(MANIFEST.read_text()) if x["name"] in wanted]
    if len(specs) != len(ids):
        raise ValueError("Some requested members are absent from the lock")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(download_record, specs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument("--workers", type=int, default=5)
    cmd = parser.parse_args()
    selected = sum(STAGES.values(), ()) if cmd.stage == "all" else STAGES[cmd.stage]
    print(fetch(selected, cmd.workers))
