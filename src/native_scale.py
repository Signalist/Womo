"""Independently test a fixed innovation-conditioned Gaussian variance."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd

from native_innovation import report, run_cases


CONFIG = Path("configs/icml/native_scale.json")
CACHE = Path("cache/icml/native_scale")
RESULT = Path("results/icml/native_scale.json")


def source(cfg):
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = CACHE / "dataset.rar"
    if not archive.exists():
        with NamedTemporaryFile(dir=CACHE, suffix=".rar.part", delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--connect-timeout", "25",
                            "--max-time", "1800", "--silent", "--show-error", "--output", str(staged),
                            cfg["archive_url"]], check=True)
            with staged.open("rb") as handle:
                if file_digest(handle, "sha256").hexdigest() != cfg["archive_sha256"]:
                    raise ValueError("Downloaded chest archive failed its checksum")
            staged.replace(archive)
        finally:
            staged.unlink(missing_ok=True)
    with archive.open("rb") as handle:
        assert file_digest(handle, "sha256").hexdigest() == cfg["archive_sha256"]
    return archive.resolve()


def recording(file, cfg):
    fields = cfg["acceleration_columns"]
    frame = pd.read_csv(file, usecols=fields)
    x = frame[fields].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x).all(axis=1)
    limits = np.r_[0, np.flatnonzero(valid[1:] != valid[:-1])+1, len(x)]
    windows = []
    retained = 0
    width = cfg["window_frames"]
    for start, end in zip(limits, limits[1:]):
        if start == end or not valid[start]:
            continue
        values = x[start:end:cfg["stride"]]
        retained += len(values)
        keep = len(values)//width*width
        if keep:
            windows.append(values[:keep].reshape(-1,width,3))
    data = np.concatenate(windows) if windows else np.empty((0,width,3))
    return data, dict(input_rows=len(x), invalid_rows=int((~valid).sum()), retained_rows=len(data)*width,
                      stride_rows=retained, windows=len(data))


def run(cfg):
    archive = source(cfg)
    with TemporaryDirectory(dir=CACHE, prefix="extracted-") as path:
        subprocess.run(["unrar", "e", "-inul", str(archive), "DatasetHAR/SynchronizedDataSubject*_etiquetado.csv", path + "/"],
                       check=True,stdout=subprocess.DEVNULL)
        paths = {}
        for file in Path(path).rglob("SynchronizedDataSubject*_etiquetado.csv"):
            match = re.fullmatch(cfg["file_pattern"], file.name)
            assert match, file.name
            person = int(match[1])
            assert person not in paths
            paths[person] = file
        assert sorted(paths)==list(range(1,cfg["available_people"]+1))
        result = run_cases(cfg,np.array(sorted(paths)),lambda person: recording(paths[person],cfg),
                           primary="gaussian_scaled",controls=("gaussian","learned","student"))
    windows = result["windows"]
    full = cfg["window_frames"]-cfg["prefix_frames"]
    test_full = full*windows["test"]
    fits = full*(windows["forecast"]+windows["calibration"])
    requests = result["outcomes"]["gaussian_scaled"]["requests"]
    result["analytic_only_extra_pilots_saving"] = (test_full-requests-fits)/test_full
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    report(result)
    print("analytic_only_extra_pilots_saving",result["analytic_only_extra_pilots_saving"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run","stats"))
    if parser.parse_args().action == "run":
        run(json.loads(CONFIG.read_text()))
    else:
        result = json.loads(RESULT.read_text())
        report(result)
        print("analytic_only_extra_pilots_saving",result["analytic_only_extra_pilots_saving"])
