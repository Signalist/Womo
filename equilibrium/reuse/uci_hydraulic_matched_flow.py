"""Replay matched-flow pressure decisions from the public ZeMA hydraulic rig."""

import argparse
import csv
from hashlib import file_digest
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).parent
PREFIX = "uci-hydraulic-matched-flow"
DIGEST = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
CHANNELS = ("flow", "temperature", "filter_drop", "cooler_drop", "total_drop")
PROFILE_FIELDS = ("cooler_grade", "valve_grade", "pump_leak", "accumulator_bar")
LEVELS = ("low", "center", "high")
SENSITIVITIES = (0, 0.025, 0.05)


def read_window(archive, name, rate, start=20, stop=40):
    with archive.open(name + ".txt") as stream:
        data = np.loadtxt(stream, usecols=range(start * rate, stop * rate))
    assert data.shape == (2205, (stop - start) * rate) and np.isfinite(data).all()
    return data


def records(path):
    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == DIGEST
    with ZipFile(path) as archive:
        with archive.open("profile.txt") as stream:
            conditions = np.loadtxt(stream, dtype=int)
        flow = read_window(archive, "FS2", 10, 0, 60)
        q = flow[:, 200:400]
        temp = read_window(archive, "TS3", 1)
        ps4, ps5, ps6 = (read_window(archive, channel, 100) for channel in ("PS4", "PS5", "PS6"))
        samples = (q, temp, ps4 - ps5, ps5 - ps6, ps4 - ps6)
        summaries = np.stack([np.quantile(values, (0.05, 0.5, 0.95), axis=1).T for values in samples], axis=1)
        # Reparse hand-selected cycle identities and independently obtain their centers.
        small = {}
        for name, rate in (("FS2", 10), ("TS3", 1), ("PS4", 100), ("PS5", 100), ("PS6", 100)):
            with archive.open(name + ".txt") as stream:
                small[name] = {i: list(map(float, line.split()[20*rate:40*rate]))
                               for i, line in enumerate(stream) if i in (0, 113, 1023, 2204)}
        for i in small["FS2"]:
            pressure = [small[name][i] for name in ("PS4", "PS5", "PS6")]
            differences = [[u-v for u, v in zip(pressure[a], pressure[b], strict=True)]
                           for a, b in ((0, 1), (1, 2), (0, 2))]
            alternative = list(map(median, [small["FS2"][i], small["TS3"][i], *differences]))
            np.testing.assert_array_equal(alternative, summaries[i, :, 1])

    groups, keys, stable, qualified = grouped(summaries, conditions)
    healthy = [bounds[-1, 1] for key, (*_, bounds) in groups.items() if key[0] == 100]
    caps = np.quantile(healthy, (.25, .5, .75))
    return groups, caps, keys, stable, qualified, availability(flow, conditions)


def grouped(summaries, conditions):
    assert conditions.shape == (2205, 5)
    stable = conditions[:, 4] == 0
    q0, qmid, q1 = summaries[:, 0, :].T
    qualified = stable & (qmid > 0) & (q1 - q0 <= 0.02 * qmid)
    keys = sorted({tuple(row[:4]) for row in conditions})
    groups = {}
    for key in keys:
        belongs = np.all(conditions[:, :4] == key, axis=1)
        usable = belongs & qualified
        if usable.sum() >= 3:
            groups[key] = (int(belongs.sum()), int(np.sum(belongs & stable)), int(usable.sum()),
                           np.median(summaries[usable], axis=0))
    return groups, len(keys), int(stable.sum()), int(qualified.sum())


def expanded(bounds, width):
    return (bounds[0] - width, bounds[-1] + width)


def matching_flow(first, second):
    q0, q1 = expanded(first, .05), expanded(second, .05)
    return abs(first[1] - second[1]) <= .1 and max(q0[0], q1[0]) <= min(q0[1], q1[1])


def availability(flow, conditions):
    rows = [("start_s", "stop_s", "qualified_cycles", "cooler_grade", "pairs", "matched", "min_gap_lpm")]
    for start in (0, 20, 40):
        q = flow[:, start*10:(start+20)*10]
        summary = np.quantile(q, (.05, .5, .95), axis=1).T[:, None, :]
        groups, _, _, qualified = grouped(summary, conditions)
        for grade in (20, 3):
            pairs = [(record[-1][0], groups[(100, *key[1:])][-1][0])
                     for key, record in groups.items() if key[0] == grade and (100, *key[1:]) in groups]
            rows.append((start, start+20, qualified, grade, len(pairs),
                         sum(matching_flow(a, b) for a, b in pairs),
                         min((abs(a[1] - b[1]) for a, b in pairs), default="")))
    return rows


def classify(interval, cap):
    low, high = interval
    if high <= cap:
        return "accept"
    return "reject" if low > cap else "unresolved"


def predicted_pressure(health_pressure, health_flow, new_flow):
    assert health_flow[0] > 0 and new_flow[0] > 0
    lo, hi = health_pressure
    if hi < 0:
        return (-np.inf, np.inf)
    return (max(0, lo) / health_flow[1] * new_flow[0], hi / health_flow[0] * new_flow[1])


def rows(groups, caps):
    headers = [
        (*PROFILE_FIELDS, "cycles", "stable_cycles", "qualified_cycles",
         *(f"{channel}_{level}" for channel in CHANNELS for level in LEVELS)),
        (*PROFILE_FIELDS, "matched_flow", "flow_difference", "temperature_difference",
         "filter_drop_difference", "cooler_drop_difference", "total_drop_difference",
         "sensor_guard_bar", "cap_bar", "healthy", "changed", "carry_pressure", "carry_resistance"),
    ]
    profiles, comparisons = ([header] for header in headers)
    for key, (n, stable, count, obs) in groups.items():
        profiles.append((*key, n, stable, count, *obs.flatten()))
        control = (100, *key[1:])
        if key[0] == 100 or control not in groups:
            continue
        healthy = groups[control][-1]
        delta = obs[:, 1] - healthy[:, 1]
        q0, q1 = expanded(healthy[0], .05), expanded(obs[0], .05)
        matched = matching_flow(healthy[0], obs[0])
        for sensor_guard in SENSITIVITIES:
            pressure0, pressure1 = expanded(healthy[-1], 2*sensor_guard), expanded(obs[-1], 2*sensor_guard)
            for cap in caps:
                carry = classify(pressure0, cap) if matched else ""
                model = classify(predicted_pressure(pressure0, q0, q1), cap) if matched else ""
                comparisons.append((*key, int(matched), *delta, sensor_guard, cap, classify(pressure0, cap),
                                    classify(pressure1, cap), carry, model))
    return profiles, comparisons


def save(path, table, verify):
    formatted = [[f"{value:.9f}" if isinstance(value, (float, np.floating)) else str(value)
                  for value in row] for row in table]
    if verify:
        with path.open(newline="") as stream:
            assert list(csv.reader(stream)) == formatted
    else:
        temporary = path.with_suffix(".pending")
        with temporary.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(formatted)
        temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    groups, caps, keys, stable, qualified, flow_audit = records(args.archive)
    profiles, comparisons = rows(groups, caps)
    save(HERE / f"{PREFIX}-profiles.csv", profiles, args.verify)
    save(HERE / f"{PREFIX}-decisions.csv", comparisons, args.verify)
    save(HERE / f"{PREFIX}-availability.csv", flow_audit, args.verify)
    print(f"{stable} stable cycles, {qualified} flow-qualified cycles, {len(groups)}/{keys} supported configurations.")
    print(f"Checked {len(comparisons)-1} candidate rows, with {sum(row[4] for row in comparisons[1:])} passing flow matching.")
