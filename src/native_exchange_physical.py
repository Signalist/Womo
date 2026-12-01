"""Three forecasts on previously scored native gas-array measurements."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from joint_decode_data import Record
from joint_decode_experiment import regressor
from native_exchange_weather import (LOCK, evaluate, fit_mapping, model_pair, signatures, slices,
                                     station_table, summarize)
from twin_native_noise import ARCHIVE, FIT, development, digest, example, members, series


REDUCED = Path("configs/icml/native_exchange_physical.json")


def short(record):
    return Record(record.metadata, record.features[:, :6], record.persistence, record.future)


def fit():
    full = json.loads(FIT.read_text())
    assert digest(ARCHIVE) == full["archive_sha256"]
    offset, scale = np.asarray(full["mean"]), np.asarray(full["std"])
    with ZipFile(ARCHIVE) as archive:
        names = members(archive)
        train = [example((x-offset)/scale) for x in development(archive, names, 1)[0]]
        pilot = [example((x-offset)/scale) for x in development(archive, names, 2)[0]]
    lock = {"reduced_model": regressor([short(r) for r in train]), "signature": signatures()}
    maps = [slices(r.future, model_pair(r, lock, full, short), full) for r in pilot]
    lock["later_mapping"] = fit_mapping(maps)
    with REDUCED.open("x") as stream:
        json.dump(lock, stream, indent=2, allow_nan=False)
        stream.write("\n")


def work(item):
    board, group, filename, lock, full = item
    with ZipFile(ARCHIVE) as archive:
        values, _ = series(archive, filename)
    row = {"source": Path(filename).name, "board": board, "group": group, "windows": len(values)}
    if len(values):
        record = example((values - full["mean"])/full["std"])
        row.update(evaluate(record.future, model_pair(record, lock, full, short), full, lock["later_mapping"]))
    return row


def test():
    lock, full = json.loads(REDUCED.read_text()), json.loads(FIT.read_text())
    assert lock["signature"] == signatures() == json.loads(LOCK.read_text())["signature"]
    assert digest(ARCHIVE) == full["archive_sha256"]
    with ZipFile(ARCHIVE) as archive:
        names = members(archive)
    jobs = [(board, group, filename, lock, full)
            for (board, group, _), filename in sorted(names.items()) if board >= 3]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(work, jobs))
    frame = pd.DataFrame(rows)
    frame.to_csv(station_table("physical"), index=False)
    summarize(frame, "physical")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    if parser.parse_args().stage == "fit":
        fit()
    else:
        test()
