"""Independently reconstruct saved field scores and enumerate daily decisions."""

from datetime import date, datetime, timedelta, timezone
from itertools import product
import io
import json
import subprocess

import h5py
import numpy as np
import pandas as pd

from falkenberg_data import ARCHIVE, OUT, SOURCE, fingerprint, lidar_members
from falkenberg_audit import FIT, PILOT_LOCK


def cartesian(lat, lon):
    lat, lon = np.deg2rad([lat, lon])
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def directions(site, elevation):
    trace = []
    for j, (lat, lon) in enumerate(site[:2]):
        latitude, longitude = np.deg2rad([lat, lon])
        east = np.array([-np.sin(longitude), np.cos(longitude), 0])
        north = np.array(
            [
                -np.sin(latitude) * np.cos(longitude),
                -np.sin(latitude) * np.sin(longitude),
                np.cos(latitude),
            ]
        )
        target = cartesian(*site[2])
        bearing = np.array([east @ target, north @ target])
        vertical = np.sin(np.deg2rad(elevation[j]))
        trace.append(
            [*(bearing / np.linalg.norm(bearing) * np.sqrt(1 - vertical**2)), vertical]
        )
    return np.array([*trace, [0, 0, 1]])


def verify_scores(rows, coverage, model, calibration):
    members = lidar_members()
    mu, covariance = np.array(calibration["center"]), np.array(
        calibration["covariance"]
    )
    discrepancy = 0.0
    separation = []
    for day, frame in rows.groupby("day"):
        day_record = coverage.loc[day]
        key = date.fromisoformat(day).strftime("%Y%m%d")
        sonic = (SOURCE / f"sonic-{key}.nc").read_bytes()
        lidar = subprocess.check_output(
            ["unrar", "p", "-inul", str(ARCHIVE), members[key]]
        )
        assert (
            fingerprint(sonic) == day_record.sonic_sha
            and fingerprint(lidar) == day_record.lidar_sha
        )
        with h5py.File(io.BytesIO(sonic)) as a:
            sonic_time = a["time_bnds"][:, 0]
            winds = np.array([-a["v"][:], a["u"][:], a["w"][:]]).T
            tower = a["lat"][()], a["lon"][()]
        if frame.start.min() - 3600 < sonic_time[0]:
            previous = date.fromisoformat(day) - timedelta(days=1)
            filename = SOURCE / f"sonic-{previous:%Y%m%d}.nc"
            assert (
                fingerprint(filename.read_bytes())
                == coverage.loc[previous.isoformat(), "sonic_sha"]
            )
            with h5py.File(filename) as a:
                sonic_time = np.r_[a["time_bnds"][:, 0], sonic_time]
                previous_winds = np.array([-a["v"][:], a["u"][:], a["w"][:]]).T
                winds = np.vstack([previous_winds, winds])
        with h5py.File(io.BytesIO(lidar)) as a:
            column = a["height"][:].argmin()
            base = a["time"].attrs["units"].decode().split(" since ")[-1]
            time = a["time"][:] + int(
                datetime.fromisoformat(base).replace(tzinfo=timezone.utc).timestamp()
            )
            serials = (74, 75, 161)
            signal = np.array([a[f"radVel{x}"][:, column] for x in serials]).T
            elevation = np.array([a[f"Elevation{x}"][:, column] for x in serials]).T
            quality = np.array([a[f"QF{x}"][:, column] for x in serials]).T
            site = [(a[f"lat{x}"][()], a[f"lon{x}"][()]) for x in serials]
        separation.append(
            6371008.8
            * np.arccos(np.clip(cartesian(*tower) @ cartesian(*site[2]), -1, 1))
        )
        for window in frame.itertuples():
            bins = window.start + np.arange(-6, 2) * 600
            positions = np.searchsorted(sonic_time, bins)
            np.testing.assert_array_equal(sonic_time[positions], bins)
            x, scored = winds[positions[:6]].ravel(), winds[positions[6:]].astype(float)
            correction = (
                np.asarray(model["coefficient"]).T
                @ ((x - model["center"]) / model["scale"])
                + model["intercept"]
            ).reshape(2, 3)
            persisted = x[-3:]
            future = persisted + correction
            gap = (
                np.linalg.norm(scored - persisted) ** 2
                - np.linalg.norm(scored - future) ** 2
            ) / 6
            anchor = (future + persisted) / 2
            measured, raw_vector, ns = [], [], []
            for i, bin_start in enumerate(bins[6:]):
                ix = (
                    (bin_start <= time)
                    & (time < bin_start + 600)
                    & np.all(quality == 0, axis=1)
                    & np.isfinite(signal).all(1)
                    & np.isfinite(elevation).all(1)
                )
                assert len(set(time[ix] // 60)) >= 8
                ns.append(ix.sum())
                q = directions(site, elevation[ix].mean(0))
                native = signal[ix].mean(0)
                measured.append(native - q @ anchor[i])
                raw_vector.append(np.linalg.lstsq(q, native, rcond=None)[0])
            assert window.count == min(ns)
            native = np.ravel(measured)
            raw_vector = np.array(raw_vector)
            d = correction.ravel() / 3
            base_score = d @ mu[:6]
            full_score = (
                np.linalg.norm(raw_vector - persisted) ** 2
                - np.linalg.norm(raw_vector - future) ** 2
            ) / 6
            full_models = []
            for indices in ([0, 3], [1, 4], [2, 5], list(range(6))):
                indices = np.array(indices)
                cov_index = indices + 6
                block = covariance[cov_index[:, None], cov_index]
                penalty = max(1e-12, 1e-3 * np.trace(block) / len(indices))
                right_hand = covariance[cov_index, :6] @ d
                coef = np.linalg.lstsq(
                    block + penalty * np.eye(len(indices)), right_hand, rcond=None
                )[0]
                full_models.append(
                    (
                        coef @ block @ coef,
                        base_score + coef @ (native[indices] - mu[cov_index]),
                    )
                )
            best = max(range(3), key=lambda j: full_models[j][0])
            assert best == window.beam
            expected = [
                gap,
                full_score,
                base_score,
                full_models[best][1],
                full_models[-1][1],
                full_models[-1][0],
                np.linalg.norm(raw_vector - scored) / np.sqrt(6),
            ]
            archived = [
                window.dense,
                window.lidar,
                window.baseline,
                window.one,
                window.full,
                window.leverage,
                window.displacement,
            ]
            np.testing.assert_allclose(expected, archived, atol=5e-11, rtol=2e-12)
            discrepancy = max(
                discrepancy, float(np.max(np.abs(np.array(expected) - archived)))
            )
    return discrepancy, min(separation), max(separation)


def evaluate_triplets(rows):
    days = []
    for date_value, group in rows.groupby("day"):
        n = len(group) // 3 * 3
        if n == 0:
            continue
        g = group.iloc[:n]
        true = g.dense.mean()
        base = g.baseline.mean()
        result = {"day": date_value, "n": n}
        order = np.argsort(g.leverage.to_numpy(), kind="stable")
        for arm, order_ix in [("chronological", np.arange(n)), ("sorted", order)]:
            for kind in ("full", "lidar"):
                correction = (g[kind] - g.baseline).to_numpy()[order_ix].reshape(-1, 3)
                estimates = np.fromiter(
                    (base + sum(x) / len(correction) for x in product(*correction)),
                    dtype=float,
                )
                result[f"{kind}_{arm}"] = np.mean((estimates > 0) != (true > 0)) * abs(
                    true
                )
        for kind in ("full", "lidar"):
            corrected = (
                base + (g[kind] - g.baseline).to_numpy()[order[-n // 3 :]].sum() / n
            )
            result[f"{kind}_largest"] = float((corrected > 0) != (true > 0)) * abs(true)
        result["one"] = float((g.one.mean() > 0) != (true > 0)) * abs(true)
        result["baseline"] = float((base > 0) != (true > 0)) * abs(true)
        days.append(result)
    return pd.DataFrame(days)


def main():
    lock = json.loads(PILOT_LOCK.read_text())
    rows = pd.read_csv(OUT / "falkenberg_test_windows.csv")
    coverage = pd.read_csv(OUT / "falkenberg_test_sources.csv").set_index("day")
    daily = pd.read_csv(OUT / "falkenberg_test_days.csv").set_index("day")
    pilot = pd.read_csv(OUT / "falkenberg_pilot_windows.csv")
    diff, minimum, maximum = verify_scores(
        rows, coverage, json.loads(FIT.read_text()), lock
    )
    exact = evaluate_triplets(rows).set_index("day")
    ex_pilot = evaluate_triplets(pilot)
    mc_errors = {}
    for name in ("chronological", "sorted", "largest"):
        error = np.abs(exact[f"full_{name}"] - daily[name + "_regret"])
        mc_errors[name] = float(error.mean())
        assert error.mean() < 0.001
    np.testing.assert_allclose(exact.one, daily.one_regret, atol=1e-14)
    fixed = lock["best_complete"]
    main_difference = (exact.one - exact[f"full_{fixed}"]).mean()
    posthoc_choice = min(
        ("lidar_chronological", "lidar_sorted", "lidar_largest"),
        key=lambda k: ex_pilot[k].mean(),
    )
    rng = np.random.default_rng(47922)
    inds = rng.integers(len(exact), size=(20000, len(exact)))

    def effect(comp):
        contrast = (exact.one - exact[comp]).to_numpy()
        return dict(
            difference=float(contrast.mean()),
            interval=np.quantile(contrast[inds].mean(1), [0.025, 0.975]).tolist(),
        )

    report = dict(
        audited_windows=len(rows),
        maximum_source_score_discrepancy=diff,
        tower_to_vertical_lidar_metres=[minimum, maximum],
        exact_primary_difference=main_difference,
        exact_against_no_read=effect("baseline"),
        exact_regret=exact.drop(columns="n").mean().to_dict(),
        primary_mc_mean_abs_discrepancy=mc_errors,
        retrospective_full_rule=posthoc_choice,
        retrospective_difference=effect(posthoc_choice),
    )
    exact.to_csv(OUT / "falkenberg_exact_days.csv")
    (OUT / "falkenberg_replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
