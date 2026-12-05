"""Frozen forecast windows for joint decoding on NOAA stations and UCI motion records."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from ndbc_deployment import COLUMNS, ROOT as NOAA_DATA, fetch as weather_fetch, records as weather_records


DATA = Path("data/packet_value/joint_decode")
DSA_URL = "https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip"
DSA_MEMBER = re.compile(r"(?:^|/)a\d{2}/p([1-8])/s\d{2}\.txt$")
TEST_SITES = {
    "new_england": ("44020", "44025"), "western_atlantic": ("41013", "41043"),
    "gulf": ("42012", "42055"), "pacific_northwest": ("46022", "46089"),
    "california": ("46014", "46054"), "alaska": ("46060", "46083"),
    "central_pacific": ("51003", "51101"), "great_lakes": ("45003", "45008"),
}


@dataclass
class Record:
    metadata: dict
    features: np.ndarray
    persistence: np.ndarray
    future: np.ndarray


def weather_members(split):
    if split == "test":
        return [(region, station, 2025) for region, pair in TEST_SITES.items() for station in pair]
    return list(weather_records(split))


def read_weather(path, region, site, year):
    return weather_panels(path, region, site, year, require_later=True)[0]


def weather_panels(path, region, site, year, *, require_later):
    record, issue, valid = weather_sequence(path,region,site,year,12 if require_later else 9)
    return record, issue, valid.all(axis=1)


def weather_sequence(path, region, site, year, initial_hours):
    """Admit on the specified public prefix and retain per-hour response availability."""
    if not 3<=initial_hours<=12:
        raise ValueError("Weather histories require 3 to 12 valid initial hours")
    with gzip.open(path, "rt", encoding="ascii") as stream:
        columns = stream.readline().split()
        columns[:5] = ("year", "month", "day", "hour", "minute")
        data = pd.read_csv(stream, sep=r"\s+", comment="#", names=columns, na_values="MM")
    stamp = pd.to_datetime(data[columns[:5]], utc=True)
    keep = stamp.dt.year.eq(year)
    data = data.loc[keep].copy()
    stamp = stamp[keep]
    data["clock"] = stamp.astype("datetime64[ns, UTC]").astype("int64") // 60_000_000_000
    data["hourly_slot"] = stamp.dt.floor("h")
    index = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", freq="h", inclusive="left", tz="UTC")
    hourly = (data.sort_values("clock", kind="stable").drop_duplicates("hourly_slot", keep="last")
              .set_index("hourly_slot").reindex(index))
    values = hourly[list(COLUMNS)].to_numpy(dtype=float).reshape(-1, 12, 3)
    steps = np.diff(hourly.clock.to_numpy().reshape(-1, 12), axis=1)
    valid = ((values >= [0, 850, -80]) & (values <= [100, 1100, 65])).all(axis=2)
    valid &= values[:, :, 0] != 99
    valid[:, 1:] &= (steps >= 30) & (steps <= 90)
    eligible = valid[:, :initial_hours].all(axis=1)
    values = (values[eligible] - [8, 1013, 15]) / [5, 8, 4]
    issue = index[2::12][eligible]
    clock = 2*np.pi*np.column_stack([issue.hour/24, (issue.dayofyear-1)/365.25])
    anchor = values[:, 2]
    features = np.column_stack([anchor, (values[:, :2] - anchor[:, None]).reshape(len(anchor), 6),
                                np.sin(clock), np.cos(clock)])
    info = {"cohort": "weather", "group": region, "source": f"{site}-{year}", "possible": len(eligible),
            "observed": int(eligible.sum()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size}
    record = Record(info, features, np.tile(anchor, (1, 9)), values[:, 3:].reshape(len(anchor), 27))
    return record, issue, valid[eligible]


def weather(split):
    members = weather_members(split)
    NOAA_DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(weather_fetch, members))
    return [read_weather(path, *key) for path, key in zip(paths, members)]


def dsa_source():
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "dsa.zip"
    if not path.exists():
        with urlopen(DSA_URL, timeout=90) as request, path.with_suffix(".part").open("wb") as file:
            for block in iter(lambda: request.read(2**20), b""):
                file.write(block)
        path.with_suffix(".part").replace(path)
    return path


def subject_segments(zip_file, subject):
    matches = [name for name in zip_file.namelist() if (key := DSA_MEMBER.search(name)) and key[1] == subject]
    if len(matches) != 19*60:
        raise ValueError(f"Unexpected DSA source structure for p{subject}: {len(matches)}")
    records = []
    for name in sorted(matches):
        with zip_file.open(name) as stream:
            rows = np.loadtxt(stream, delimiter=",", dtype=float)
        if rows.shape != (125, 45):
            raise ValueError(f"Unexpected array shape at {name}")
        values = rows[:, (0, 1, 2, 27, 28, 29)]
        if np.isfinite(values).all():
            records.extend(values[:120].reshape(2, 60, 6))
    return np.stack(records), 2*len(matches)


def dsa_examples(values):
    """Reorder the two sensed groups and the separate deployment window."""
    def reshape_group(series):
        return series[:, :, (0, 1, 2, 3, 4, 5)].reshape(len(series), 3, 2, 3).transpose(0, 2, 1, 3).reshape(len(series), 18)
    anchor = values[:, 15, :]
    features = np.column_stack([anchor, (values[:, 8:15, :] - anchor[:, None]).reshape(len(anchor), 42)])
    audit = reshape_group(values[:, [18, 21, 24]])
    deployment = reshape_group(values[:, [30, 36, 42]])
    repeats = reshape_group(np.repeat(anchor[:, None, :], 3, axis=1))
    return features, np.tile(repeats, (1, 2)), np.column_stack([audit, deployment])


def motion(split):
    subjects = {"training": ("1", "2"), "pilot": ("3",), "test": tuple("45678")}[split]
    path = dsa_source()
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    with ZipFile(path) as outer:
        source_zip = outer if any(DSA_MEMBER.search(name) for name in outer.namelist()) else ZipFile(
            BytesIO(outer.read(next(name for name in outer.namelist() if Path(name).name == "data.zip"))))
        try:
            outputs = []
            for subject in subjects:
                values, possible = subject_segments(source_zip, subject)
                info = {"cohort": "motion", "group": f"p{subject}", "source": f"p{subject}",
                        "possible": possible, "observed": len(values), "sha256": digest,
                        "bytes": path.stat().st_size}
                outputs.append(Record(info, *dsa_examples(values)))
            return outputs
        finally:
            if source_zip is not outer:
                source_zip.close()


SOURCES = {"weather": weather, "motion": motion}
