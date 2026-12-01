"""Read selected, CRC-checked DICOM series from the Stanford AS4DF ZIP."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import struct
import time
import zipfile
import zlib

import requests

ROOT = Path("data/packet_value/as4df")
URL = "https://stacks.stanford.edu/file/druid:dz488kx6180/dicoms.zip"
CENTRAL_SHA = "0f3ffe4637682e1ab284366f28656343798d7f1a558b44bcfa119eabc2381543"


def byte_range(start, stop):
    for attempt in range(3):
        try:
            tag = f"{start}-{stop-1}"
            with requests.get(URL, params={"range": tag}, headers={"Range": "bytes="+tag},
                              stream=True, timeout=(30, 120)) as r:
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {tag}/3566398382":
                    raise OSError(f"Unexpected HTTP range {r.status_code}")
                data = r.content
                if len(data) != stop-start:
                    raise OSError("Truncated ZIP range")
                return data
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def directory():
    ROOT.mkdir(parents=True, exist_ok=True)
    central = ROOT / "central.zip"
    if not central.exists():
        buf = byte_range(3549418767, 3566398284)
        end = struct.pack("<4s4H2IH", b"PK\x05\x06", 0, 0, 65535, 65535, len(buf), 0, 0)
        data = buf+end
        if hashlib.sha256(data).hexdigest() != CENTRAL_SHA:
            raise ValueError("Source ZIP directory has changed")
        central.write_bytes(data)
    data = central.read_bytes()
    if hashlib.sha256(data).hexdigest() != CENTRAL_SHA:
        raise ValueError("ZIP directory checksum failed")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return z.infolist()


def selected(model):
    groups = {}
    for item in directory():
        parts = item.filename.split("/")
        if not item.file_size or parts[:2] != ["dicoms", model]:
            continue
        plane = parts[2].startswith("2DPC_")
        volume = parts[2] == "4DFLOWWIP_50F" and "_P_" in parts[3]
        if plane or volume:
            groups.setdefault(parts[-2], []).append(item)
    if len(groups) != 17:
        raise ValueError(f"Unexpected number of series for {model}: {list(groups)}")
    return groups


def blocks(items):
    begin = 0
    for i in range(1, len(items)):
        if items[i].header_offset - items[begin].header_offset > 8 * 2**20:
            yield items[begin:i]
            begin = i
    yield items[begin:]


def path_for(items):
    return ROOT / f"{items[0].header_offset}.bin"


def extract_block(items, buf):
    base = items[0].header_offset
    for item in items:
        offset = item.header_offset-base
        if buf[offset:offset+4] != b"PK\x03\x04":
            raise ValueError("Invalid local header")
        name, extra = struct.unpack_from("<HH", buf, offset+26)
        start = offset+30+name+extra
        raw = zlib.decompress(buf[start:start+item.compress_size], -15)
        if len(raw) != item.file_size or zlib.crc32(raw) != item.CRC:
            raise ValueError("Invalid member CRC or size")
        yield raw


def download(items):
    file = path_for(items)
    if file.exists():
        return
    last = items[-1]
    buf = byte_range(items[0].header_offset, last.header_offset + 30 + len(last.filename.encode()) +
                     4096 + last.compress_size)
    for _ in extract_block(items, buf):
        pass
    temp = file.with_suffix(".part")
    temp.write_bytes(buf)
    temp.replace(file)


def series(items):
    for chunk in blocks(items):
        yield from extract_block(chunk, path_for(chunk).read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["m_c1", "m_c2", "m_r", "all"])
    model = parser.parse_args().model
    for m in (["m_c1", "m_c2", "m_r"] if model == "all" else [model]):
        groups = selected(m)
        chunks = [chunk for group in groups.values() for chunk in blocks(group)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(download, chunks))
        print(m, len(groups), sum(map(len, groups.values())), "DICOM files", flush=True)
