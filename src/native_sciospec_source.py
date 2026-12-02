"""Fetch the locked ScioSpec members directly from the publisher ZIP archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import json
from pathlib import Path
import shutil
from struct import Struct
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zlib import crc32, decompress

LOCK = Path("configs/icml/native_sciospec.json")
STEADY_LOCK = Path("configs/icml/native_sciospec_steady.json")
ROOT = Path("data/native_sciospec")
LOCAL_HEADER = Struct("<4s5H3I2H")


def csv_path(member, root=ROOT):
    return root / f"d{member['diameter_mm']:02d}_r{member['radius_mm']:02d}.csv"


def validate(payload, member):
    if len(payload) != member["bytes"] or f"{crc32(payload):08x}" != member["crc32"]:
        raise ValueError(f"Incorrect length or CRC for {member['path']}.")


def valid_cache(member, root=ROOT):
    path = csv_path(member, root)
    if path.exists():
        validate(path.read_bytes(), member)
        return True
    return False


def save(payload, member, root=ROOT):
    validate(payload, member)
    path = csv_path(member, root)
    temporary = path.with_suffix(".part")
    temporary.write_bytes(payload)
    temporary.replace(path)


def read_range(archive, start, length):
    stop = start + length - 1
    expected = f"bytes {start}-{stop}/{archive['size']}"
    headers = {"Range": f"bytes={start}-{stop}", "User-Agent": "ScioSpec audit reproduction"}
    request = Request(archive["url"], headers=headers)
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Publisher did not honor {expected}. Use --full-archive.")
                payload = response.read(length + 1)
            if len(payload) == length:
                return payload
            raise OSError(f"Incomplete transfer for {expected}.")
        except (HTTPError, URLError, OSError):
            if attempt == 3:
                raise
            sleep(2**attempt)


def fetch_member(archive, member, root=ROOT):
    if valid_cache(member, root):
        return
    offset = member["local_header"]
    header = read_range(archive, offset, LOCAL_HEADER.size)
    signature, _, flags, method, _, _, _, _, _, name_size, extra_size = LOCAL_HEADER.unpack(header)
    if signature != b"PK\x03\x04" or flags & 1 or method != 8 or method != member["method"]:
        raise ValueError(f"Unsupported local ZIP header for {member['path']}.")
    start = offset + LOCAL_HEADER.size
    file_start = name_size + extra_size
    data = read_range(archive, start, file_start + member["zip_bytes"])
    if data[:name_size].decode("ascii") != member["path"]:
        raise ValueError("Local member name differs from the lock.")
    save(decompress(data[file_start:], wbits=-15), member, root)
    print(member["path"], flush=True)


def fetch_full(archive, members, root=ROOT):
    path = root / archive["file"]
    if not path.exists():
        temporary = path.with_suffix(".part")
        request = Request(archive["url"], headers={"User-Agent": "ScioSpec audit reproduction"})
        with urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1 << 20)
        temporary.replace(path)
    with path.open("rb") as stream:
        digest = md5(usedforsecurity=False)
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != archive["publisher_md5"] or path.stat().st_size != archive["size"]:
        raise ValueError("Full download fails the pinned publisher checksum or length.")
    with ZipFile(path) as cupboard:
        for member in members:
            if not valid_cache(member, root):
                save(cupboard.read(member["path"]), member, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-archive", action="store_true")
    parser.add_argument("--steady-subset", action="store_true", help="Fetch the pilot and steady-context test only.")
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text())
    ROOT.mkdir(parents=True, exist_ok=True)
    archive = lock["archive"]
    steady = json.loads(STEADY_LOCK.read_text())
    if archive != steady["archive"]:
        raise ValueError("The two source locks identify different archives.")
    initial = [member for member in lock["members"] if not args.steady_subset or member["role"] == "pilot"]
    members = initial + steady["members"]
    if args.full_archive:
        fetch_full(archive, members)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(fetch_member, archive, member) for member in members]
            for job in jobs:
                job.result()
    print(f"Verified {len(members)} files against the pinned ZIP members.")


if __name__ == "__main__":
    main()
