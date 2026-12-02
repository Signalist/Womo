"""Freeze one-read selection on Pleasant Lake, then solve the blocked Darcy fields."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from time import process_time
from urllib.request import urlopen

import numpy as np
from scipy.optimize import linprog

from compromise_verify import ALLOCATION
from fixed_geometry import nominal_field
from heldout_pressure_acceptance import CAPS, GUARD, HERE, M, Q, READS, certify, evaluate, incidence
from local import COLS
from pair_transfer import Independent, N, Plenum
from read_one import MENU, condition, state
from read_one_pressure import regional_upper
from read_one_study import write
from regional_fit import Space


SOURCE = HERE / "pleasant-pressure-source.json"
CHOICES = HERE / "pleasant-pressure-choices.csv"
RESULTS = HERE / "pleasant-pressure-selection.csv"
TRUTH = HERE / "pleasant-pressure-truth.json.gz"
ENVELOPES = HERE / "pleasant-pressure-envelopes.csv"
TIGHT = (1.025, 1.035, 1.045)
CACHE = HERE.parents[1] / ".cache" / "pleasant-lake"
CPU_BUDGET = 240


def sources():
    manifest = json.loads(SOURCE.read_text())
    for name, expected in manifest["files"].items():
        path = CACHE / Path(name).name
        if path.is_file():
            payload = path.read_bytes()
        else:
            with urlopen(manifest["base_url"] + name, timeout=30) as response:
                payload = response.read()
        assert sha256(payload).hexdigest() == expected, name
        if not path.is_file():
            CACHE.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(".pending")
            pending.write_bytes(payload)
            pending.replace(path)
        yield Path(name).name, payload


def materials():
    raw = dict(sources())
    assert b"NLAY  4" in raw["pleasant.dis"] and b"NCOL  68" in raw["pleasant.dis"]
    assert b"k  LAYERED" in raw["pleasant.npf"]
    for layer in range(4):
        k, active = (np.loadtxt(BytesIO(raw[f"{kind}_{layer:03}.dat"]))
                     for kind in ("k", "idomain"))
        assert k.shape == active.shape == (64, 68)
        for y in range(0, 33, 16):
            for x in range(0, 33, 16):
                tile = k[y:y+N, x:x+N]
                if np.all(active[y:y+N, x:x+N] == 1) and np.all(tile > 0) and np.ptp(tile) > 0:
                    digest = sha256(tile.astype("<f8").tobytes()).hexdigest()
                    yield layer+1, y, x, digest, tile / np.sqrt(tile.min()*tile.max())


def mask_endpoints(row):
    upper, guard = regional_upper(row)
    columns = tuple(row.get("columns", COLS))
    hits, _ = incidence(columns)
    starts = np.cumsum([0] + [len(group) for group in columns[:-1]])
    low = (np.asarray(row["background"])
           + np.minimum.reduceat(hits, starts, axis=1) @ np.asarray(row["mass"])) / Q
    return low-guard, upper+guard


def halfspace_length(left, right, limit):
    """Length of the intersection of affine sublevel intervals in [0, 1]."""
    slope = right-left
    if np.any((slope == 0) & (left > limit)):
        return 0.0
    start = np.max((limit-left[slope < 0])/slope[slope < 0], initial=0)
    stop = np.min((limit-left[slope > 0])/slope[slope > 0], initial=1)
    return max(0.0, stop-start)


def cap_score(ends, cap):
    (lower_left, upper_left), (lower_right, upper_right) = ends
    hit_limit = 2*(1-1/(cap+GUARD))
    accept = halfspace_length(upper_left, upper_right, cap)
    reject = 1-halfspace_length(lower_left, lower_right, hit_limit)
    assert accept+reject <= 1+1e-10
    return accept+reject


def peak_reference(row):
    hits, groups = incidence(tuple(row["columns"]))
    result = linprog(np.r_[np.zeros(hits.shape[1]), 1],
                     A_ub=np.column_stack((hits, -np.ones(M))),
                     b_ub=-np.asarray(row["background"])/Q,
                     A_eq=np.column_stack((groups, np.zeros(len(row["mass"])))),
                     b_eq=np.asarray(row["mass"])/Q, bounds=(0, None), method="highs")
    assert result.success, result.message
    return 1/(1-result.fun/2)-1


def affine_scores(row, loc, budget):
    mass = row["mass"][loc[0]]
    points = [i*mass//32 for i in range(33)]
    assert len(set(points)) == 33
    space = Space(row, loc, [0, mass], "affine", {})
    refs = {point: peak_reference(condition(row, loc, point)) for point in points}
    budget["lp"] += len(refs)
    scores = []
    for step in (2, 1):
        chosen = points[::step]
        poses = space.poses(chosen)
        matrix = np.concatenate([poses[t][0] for t in chosen], axis=0)
        background = np.asarray([poses[t][1] for t in chosen])
        ref = np.asarray([refs[t] for t in chosen])
        lower, upper = 0.0, 1.0
        for _ in range(30):
            excess = (lower+upper)/2
            hit_cap = 2*(1-1/(1+ref+excess))
            rhs = (hit_cap[:, None]-background).ravel()
            solution = linprog(np.zeros(space.n), A_ub=matrix, b_ub=rhs,
                               A_eq=space.eq[:, :space.n], b_eq=space.rhs,
                               bounds=(0, None), method="highs",
                               options={"primal_feasibility_tolerance": 1e-9})
            budget["lp"] += 1
            if solution.success:
                upper = excess
                encoded = space.encode(solution.x)
            else:
                assert solution.status == 2, solution.message
                lower = excess
        value = upper
        hits, _ = incidence(tuple(space.cols))
        ends = np.asarray(space.allocations(encoded), dtype=float)
        conditioned = [condition(row, loc, point) for point in (0, mass)]
        end_fields = (ends / (Q*ALLOCATION)) @ hits.T
        end_fields += np.asarray([c["background"] for c in conditioned])/Q
        slopes = end_fields[1]-end_fields[0]
        replay = max(1/(1-max(end_fields[0]+(point/mass)*slopes)/2)-1-refs[point] for point in chosen)
        assert abs(replay-value) <= 2e-8, (loc, step, replay, value, np.max(end_fields), budget['lp'])
        scores.append(value)
    return scores


def pick(scores, menu, prefer=None, tolerance=1e-10):
    greatest = max(scores[i] for i in menu)
    tied = [i for i in menu if greatest-scores[i] <= tolerance]
    return prefer if prefer in tied else min(tied)


def select(row, budget):
    ends = [tuple(mask_endpoints(condition(row, loc, t)) for t in (0, row["mass"][loc[0]]))
            for loc in MENU]
    scores = np.array([affine_scores(row, MENU[i], budget) for i in READS])
    affine = [READS[pick(-values, range(len(READS)), tolerance=1e-8)] for values in scores.T]
    for stratum, caps in (("prior", CAPS[:3]), ("tight", TIGHT)):
        for cap in caps:
            cap_scores = [cap_score(pair, cap) for pair in ends]
            pair = pick(cap_scores, READS)
            all_menu = pick(cap_scores, range(len(MENU)), prefer=pair)
            yield dict(stratum=stratum, cap=f"{cap:.5f}",
                       affine17=affine[0], affine33=affine[1],
                       affine17_29=f"{scores[0,0]:.10f}", affine17_31=f"{scores[1,0]:.10f}",
                       affine33_29=f"{scores[0,1]:.10f}", affine33_31=f"{scores[1,1]:.10f}",
                       cap_pair=pair, cap_all=all_menu,
                       cap_pair_length=f"{cap_scores[pair]:.10f}",
                       cap_all_length=f"{cap_scores[all_menu]:.10f}")


def evidence(start):
    head = Independent(N)
    budget = dict(start=start, lp=0, max_lp=10000, cpu_cap=CPU_BUDGET)
    rows = []
    for layer, y, x, digest, material in materials():
        _, field = nominal_field(head, material)
        for entry in select(state(field), budget):
            rows.append(dict(layer=layer, y=y, x=x, sha256=digest, **entry))
        assert process_time()-start < CPU_BUDGET
    assert len(rows)==90
    return rows, budget["lp"]


def score(start):
    with CHOICES.open() as file:
        choices = list(csv.DictReader(file))
    rows, traces, envelopes = [], [], []
    engines = Independent(N), Plenum()
    for layer, y, x, digest, material in materials():
        selected = [entry for entry in choices if entry["sha256"] == digest]
        assert len(selected) == 6
        assert all((int(e["layer"]), int(e["y"]), int(e["x"])) == (layer, y, x) for e in selected)
        truth, cross, coarse, reads, full, _ = evaluate(material, engines)
        traces.append(dict(layer=layer, y=y, x=x, sha256=digest, head=truth.tolist(), flow=cross.tolist()))
        # A cap remains unresolved precisely between the peak lower and upper
        # bounds. An oracle can resolve it if any read can resolve it.
        coarse_lo, coarse_hi = max(1, coarse[0]), min(2, max(coarse[1]))
        oracle_lo = max(coarse_lo, *(lower for lower, _ in reads))
        oracle_hi = min(coarse_hi, *(max(upper) for _, upper in reads))
        full_lo = max(oracle_lo, full[0])
        full_hi = min(oracle_hi, max(full[1]))
        assert coarse_lo <= oracle_lo <= full_lo <= max(truth) <= full_hi <= oracle_hi <= coarse_hi
        envelopes.append(dict(layer=layer, y=y, x=x, sha256=digest, peak=f"{max(truth):.10f}",
                              coarse_lo=f"{coarse_lo:.10f}", coarse_hi=f"{coarse_hi:.10f}",
                              oracle_lo=f"{oracle_lo:.10f}", oracle_hi=f"{oracle_hi:.10f}",
                              full_lo=f"{full_lo:.10f}", full_hi=f"{full_hi:.10f}"))
        for entry in selected:
            cap = float(entry["cap"])
            passed = max(truth) <= cap
            assert passed == (max(cross) <= cap)
            measurements = {key: reads[int(entry[key])] for key in ("affine33", "cap_pair", "cap_all")}
            measurements.update(coarse=coarse, read29=reads[READS[0]], read31=reads[READS[1]], full=full)
            results = {key: certify(*pair, truth, cap)[1] for key, pair in measurements.items()}
            results["oracle"] = min(certify(*pair, truth, cap)[1] for pair in reads)
            rows.append(dict(**entry, truth_pass=int(passed), peak=f"{max(truth):.10f}",
                             **{f"{arm}_checks": count for arm, count in results.items()}))
        assert process_time()-start < CPU_BUDGET
    assert len(rows) == 90 and 2*len(traces)*(M+1)+len(traces) <= 1100
    return rows, traces, envelopes


def table(rows):
    with StringIO(newline="") as buffer:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "score", "verify"))
    phase = parser.parse_args().phase
    start = process_time()
    if phase in ("select", "verify"):
        rows, programs = evidence(start)
        if phase == "verify":
            assert table(rows) == CHOICES.read_text()
        else:
            CHOICES.write_text(table(rows))
        assert programs+15*(len(MENU)+1) <= 10000
        print("Selected", len(rows), "window-cap pairs with", programs, "LPs.", flush=True)
    if phase in ("score", "verify"):
        rows, traces, envelopes = score(start)
        if phase == "verify":
            from pressure_gap import read
            assert table(rows) == RESULTS.read_text()
            assert table(envelopes) == ENVELOPES.read_text()
            assert traces == read(TRUTH.name)
        else:
            RESULTS.write_text(table(rows))
            ENVELOPES.write_text(table(envelopes))
            write(TRUTH, traces)
        for stratum in ("prior", "tight"):
            subset = [row for row in rows if row["stratum"] == stratum]
            for arm in ("coarse", "read29", "read31", "affine33", "cap_pair", "cap_all", "oracle", "full"):
                costs = [row[f"{arm}_checks"] for row in subset]
                print(stratum, arm, sum(cost > 0 for cost in costs), sum(costs))
    print(f"{process_time()-start:.2f} CPU seconds")


if __name__ == "__main__":
    main()
