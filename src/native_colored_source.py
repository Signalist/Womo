"""Obtain the bounded, longer stationary MILUV prefixes for colored-noise replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from miluv_noise_source import SPECS, checked_range, fetch_member, parse_prefix


DATA = Path("data/packet_value/miluv_colored")
LENGTH = 128*2**20
END_SECOND = 2042
OLD_LOCK = Path("configs/icml/miluv_noise_lock.json")
SOURCE_LOCK = Path("configs/icml/native_colored_sources.json")


def source():
    spec = json.loads(SPECS.read_text())
    older = {row["device"]: row["sha256"] for row in json.loads(OLD_LOCK.read_text())["sources"]}
    DATA.mkdir(parents=True, exist_ok=True)
    last = spec["full_zip_size"]
    assert hashlib.sha256(checked_range(spec,last-65536,last-1)).hexdigest() == spec["index_tail_sha256"]
    longer = spec | {"prefix_bytes": LENGTH}
    with ThreadPoolExecutor(max_workers=3) as pool:
        devices = list(pool.map(lambda member: fetch_member(longer, member, False, DATA), spec["members"]))
    entries = []
    for device in devices:
        with (DATA/f"{device}.deflate").open("rb") as stream:
            actual = hashlib.sha256(stream.read(spec["prefix_bytes"])).hexdigest()
        if actual != older[device]:
            raise ValueError(f"The longer range for {device} differs from the original publisher prefix.")
        entries.append(parse_prefix(device, DATA, end_second=END_SECOND))
    content = json.dumps(entries, indent=2) + "\n"
    if SOURCE_LOCK.exists() and SOURCE_LOCK.read_text() != content:
        raise ValueError("The extended raw-source lock changed")
    SOURCE_LOCK.write_text(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    source()
