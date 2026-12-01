"""Read official paired Falkenberg lidar-velocity and sonic products."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import hashlib
import io
from pathlib import Path
import subprocess

import h5py
import numpy as np
import pandas as pd
import requests

from wake_stats import OUT

SOURCE = Path("data/packet_value/falkenberg")
ARCHIVE = SOURCE / "lidar.rar"
URL = "https://zenodo.org/api/records/10461733/files/Lvl1_Data_VT_withQF.rar/content"
ARCHIVE_MD5 = "0802d41c8453045fb75c0a353353bf38"
SONIC_DIRECTORY = (
    "https://icdc.cen.uni-hamburg.de/thredds/fileServer/ftpthredds/"
    "samd/data/mett/00/wind/l2/sups/rao/2020/"
)
SERIALS = (74, 75, 161)
UTC_DAY = 144 * 600
TRAIN = (date(2020, 6, 20), date(2020, 7, 3))
PILOT = (date(2020, 7, 4), date(2020, 7, 10))
TEST = (date(2020, 7, 11), date(2020, 8, 10))
OUT.mkdir(parents=True, exist_ok=True)


def periods(limits):
    start, stop = limits
    for offset in range((stop - start).days + 1):
        day = start + timedelta(days=offset)
        if not date(2020, 7, 23) <= day <= date(2020, 7, 31):
            yield day


def source_sonic(day, download=False):
    key = day.strftime("%Y%m%d")
    source = SOURCE / f"sonic-{key}.nc"
    if download:
        request = SONIC_DIRECTORY + f"sups_rao_mett00_l2_wind_v00_{key}000000.nc"
        if not source.exists():
            reply = requests.get(request, timeout=(20, 60))
            if reply.status_code != 404:
                reply.raise_for_status()
                if not reply.content.startswith(b"\x89HDF"):
                    raise ValueError(f"Unexpected sonic content on {day}")
                temp = source.with_suffix(".part")
                temp.write_bytes(reply.content)
                temp.replace(source)
    return source


def fetch():
    SOURCE.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        temp = ARCHIVE.with_suffix(".part")
        with requests.get(URL, timeout=(20, 120), stream=True) as response:
            response.raise_for_status()
            with temp.open("wb") as destination:
                for chunk in response.iter_content(1 << 20):
                    destination.write(chunk)
        if hashlib.md5(temp.read_bytes()).hexdigest() != ARCHIVE_MD5:
            raise ValueError("Unexpected publisher archive")
        temp.replace(ARCHIVE)
    lidar_members()  # validate the archive even when using a saved local copy
    with ThreadPoolExecutor(max_workers=6) as executor:
        for _ in executor.map(
            lambda dy: source_sonic(dy, download=True), periods((TRAIN[0], TEST[1]))
        ):
            pass


def fingerprint(blob):
    return hashlib.sha256(blob).hexdigest()


def sonic_day(day):
    path = source_sonic(day)
    if not path.exists():
        return None, ""
    blob = path.read_bytes()
    with h5py.File(io.BytesIO(blob), "r") as data:
        if (
            data["u"].attrs["long_name"] != b"northward_wind"
            or data["v"].attrs["long_name"] != b"eastward_wind"
        ):
            raise ValueError("Unexpected source metadata for sonic coordinates")
        bounds = data["time_bnds"][:].astype(np.int64)
        values = np.column_stack([-data["v"][:], data["u"][:], data["w"][:]])
        quality = np.column_stack(
            [data["qc_" + name][:] for name in "uvw"] + [data["qc_wind"][:]]
        )
        direction = data["wdir"][:]
        valid = (quality == 1).all(axis=1) & np.isfinite(values).all(axis=1)
        valid &= (direction < 0) | (
            direction > 50
        )  # normalized from-direction checked next
        valid &= (0 <= direction) & (direction <= 360)
        start = pd.Timestamp(day, tz="UTC").value // 10**9
        if np.any(bounds[:, 1] - bounds[:, 0] != 600) or np.any(bounds[:, 0] % 600):
            raise ValueError(f"Unexpected sonic timestamp bounds on {day}")
        if bounds[:, 0].min() < start or bounds[:, 1].max() > start + UTC_DAY:
            raise ValueError(f"Sonic file extends outside stated UTC day: {day}")
        return dict(
            times=bounds[:, 0],
            values=values.astype(float),
            direction=direction,
            valid=valid,
        ), fingerprint(blob)


def azimuth_to_target(lat, lon):
    phi1, phi2 = np.deg2rad([lat[0], lat[1]])
    change = np.deg2rad(lon[1] - lon[0])
    y = np.sin(change) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(change)
    return np.arctan2(y, x)


def direction_matrix(azimuth, elevation_deg):
    elevation = np.deg2rad(elevation_deg)
    return np.column_stack(
        [
            np.cos(elevation) * np.sin(azimuth),
            np.cos(elevation) * np.cos(azimuth),
            np.sin(elevation),
        ]
    )


def lidar_members():
    if hashlib.md5(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_MD5:
        raise ValueError("Unexpected publisher archive")
    files = subprocess.check_output(
        ["unrar", "lb", str(ARCHIVE)], text=True
    ).splitlines()
    return {
        f[-11:-3]: f
        for f in files
        if f.endswith(".nc") and ("VTStare_" in f or "VTStepStare_" in f)
    }


def native_bins(member):
    blob = subprocess.check_output(["unrar", "p", "-inul", str(ARCHIVE), member])
    with h5py.File(io.BytesIO(blob)) as data:
        height = data["height"][:]
        i = int(height.argmin())
        stamp = data["time"]
        units, origin = stamp.attrs["units"].decode().split(" since ")
        if units != "seconds":
            raise ValueError(f"Unexpected time units in {member}")
        sec = stamp[:] + pd.Timestamp(origin, tz="UTC").value // 10**9
        native = np.column_stack([data[f"radVel{k}"][:, i] for k in SERIALS])
        elev = np.column_stack([data[f"Elevation{k}"][:, i] for k in SERIALS])
        flags = np.column_stack([data[f"QF{k}"][:, i] for k in SERIALS])
        site = [(data[f"lat{k}"][()], data[f"lon{k}"][()]) for k in SERIALS]
    azi = np.array(
        [azimuth_to_target(*np.array([site[j], site[2]]).T) for j in range(2)] + [0.0]
    )
    live = (
        (flags == 0).all(axis=1)
        & np.isfinite(native).all(axis=1)
        & np.isfinite(elev).all(axis=1)
    )
    valid_time = sec[live]
    labels = (valid_time // 600) * 600
    means = {}
    # NetCDF records are time-matched by the publisher before our aggregation.
    radial, tilt = native[live], elev[live]
    for start in np.unique(labels):
        mask = labels == start
        if len(np.unique(valid_time[mask] // 60)) >= 8:
            el = tilt[mask]
            means[int(start)] = dict(
                radial=radial[mask].mean(axis=0),
                q=direction_matrix(azi, el.mean(axis=0)),
                min_angle=el.min(0),
                max_angle=el.max(0),
                count=int(mask.sum()),
            )
    return means, fingerprint(blob), int(height[i])


def lookup(limits, coordinates=False):
    summary = {}
    series = {}
    difference = []
    for day in periods(limits):
        active, sha = sonic_day(day)
        summary[day] = {"sonic_sha": sha, "valid_sonic_bins": 0}
        if active is None:
            continue
        keep = active["valid"]
        values, direction = active["values"][keep], active["direction"][keep]
        summary[day]["valid_sonic_bins"] = int(keep.sum())
        series.update(zip(active["times"][keep].tolist(), values))
        if coordinates:
            aim = np.rad2deg(np.arctan2(-values[:, 0], -values[:, 1])) % 360
            difference.extend(np.abs((aim - direction + 180) % 360 - 180))
    if coordinates and (len(difference) == 0 or np.quantile(difference, 0.99) > 0.01):
        raise ValueError(
            f"Sonic direction check failed: median |direction residual|={np.median(difference)}"
        )
    return series, summary


def histories(series, start):
    keys = [start + 600 * k for k in range(-6, 2)]
    if any(k not in series for k in keys):
        return None
    vectors = np.array([series[k] for k in keys])
    return vectors[:6].ravel(), vectors[6:]


def paired(series, summary, forecast):
    members = lidar_members()
    records = []
    for day, status in summary.items():
        key = day.strftime("%Y%m%d")
        status.update(lidar_sha="", nominal_height=0, lidar_bins=0, windows=0)
        if key not in members or not status["sonic_sha"]:
            continue
        bins, sha, height = native_bins(members[key])
        status.update(lidar_sha=sha, lidar_bins=len(bins), nominal_height=height)
        clock = pd.Timestamp(day, tz="UTC").value // 10**9
        used = -1
        for start in sorted(bins):
            if (
                start < clock
                or start + 1200 > clock + UTC_DAY
                or start < used
                or start + 600 not in bins
            ):
                continue
            agreement = histories(series, start)
            if agreement is None:
                continue
            first, second = bins[start], bins[start + 600]
            drift = np.maximum(first["max_angle"], second["max_angle"]) - np.minimum(
                first["min_angle"], second["min_angle"]
            )
            if np.max(drift) > 0.2:
                continue
            x, target = agreement
            last = x[-3:]
            correction = forecast(x).reshape(2, 3)
            midpoint = last + 0.5 * correction
            hardware = np.stack([first["radial"], second["radial"]])
            q = np.stack([first["q"], second["q"]])
            residual = target - midpoint
            projected = np.einsum("tij,tj->ti", q, midpoint)
            uncalibrated = np.linalg.solve(q, (hardware - projected)[..., None])[..., 0]
            contrast = correction.ravel() / 3
            dense_gap = np.mean(
                (target - last) ** 2 - (target - last - correction) ** 2
            )
            np.testing.assert_allclose(
                contrast @ residual.ravel(), dense_gap, atol=2e-14
            )
            records.append(
                dict(
                    day=day.isoformat(),
                    start=start,
                    drift=float(np.max(drift)),
                    count=min(first["count"], second["count"]),
                    dense_gap=dense_gap,
                    contrast=contrast,
                    residual=residual.ravel(),
                    radial=(hardware - projected).ravel(),
                    lidar=uncalibrated.ravel(),
                )
            )
            status["windows"] += 1
            used = start + 1200
    return records, summary
