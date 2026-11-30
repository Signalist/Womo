"""Fetch only the pinned model inputs and measured velocity byte ranges for the wake audit."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import requests

ROOT = Path("data/cylinder_wake")
CONFIG = Path("configs/icml")
DATASET = "https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/resolve/171ca0ef05e3ea13047f0c6d1fe31ec8fb561a38/"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def fetch(url, size, span=None):
    headers = {}
    if span is not None:
        start, total = span
        end = start + size - 1
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(4):
        try:
            with requests.get(url, params={"request": str(time.time_ns())}, headers=headers,
                              stream=True, timeout=(15, 60)) as resp:
                resp.raise_for_status()
                if span is not None and resp.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                    raise ValueError("Upstream did not return the requested byte range")
                data = bytearray()
                for part in resp.iter_content(1024 * 1024):
                    data.extend(part)
                    if len(data) > size:
                        raise ValueError("Response exceeds expected size")
            if len(data) != size:
                raise ValueError("Truncated response")
            return bytes(data)
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def install_asset(entry, root=ROOT):
    dest = root / entry["local"]
    if dest.exists() and digest(dest.read_bytes()) == entry["sha256"]:
        return
    data = fetch(entry["url"], entry["size"])
    if digest(data) != entry["sha256"]:
        raise ValueError(entry["local"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def clip_path(case, start):
    return ROOT / "clips" / f"{case['re']}_{start}.npy"


def check_clip(path, clip):
    uv = np.load(path, mmap_mode="r")
    return uv.shape == (40, 64, 128, 2) and uv.dtype == np.dtype("<f4") and all(
        digest(uv[..., j].tobytes()) == clip[k]["sha256"] for j,k in enumerate(("u", "v")))


def prepare_clip(job):
    case, clip = job
    dest = clip_path(case, clip["start"])
    if dest.exists() and check_clip(dest, clip):
        return
    fields = []
    for name in ("u", "v"):
        info = clip[name]
        data = fetch(DATASET + case["file"], info["size"], (info["offset"], case["file_size"]))
        if digest(data) != info["sha256"]:
            raise ValueError((case["re"], clip["start"], name))
        fields.append(np.frombuffer(data, "<f4").reshape(40, 64, 128))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part.npy")
    np.save(tmp, np.stack(fields, axis=-1))
    tmp.replace(dest)


def prepare():
    assets = json.loads((CONFIG / "wake_assets.json").read_text())
    cases = json.loads((CONFIG / "wake_windows.json").read_text())
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(install_asset, assets))
        list(pool.map(prepare_clip, ((c,w) for c in cases for w in c["clips"])))


if __name__ == "__main__":
    prepare()
