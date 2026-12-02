"""Stop paying for archive labels once the attainable gain is certified."""
import argparse
import json
from pathlib import Path

import numpy as np

from native_paid_bounds import ERR_TOL, archive_windows, bounds, certified, keys

SOURCE = Path("configs/icml/native_certify_early_sources.json")
RESULT = Path("results/icml/native_certify_early.json")


def audit(hits, size, depth, tail):
    lower, upper = np.array([bounds(size, depth, int(h), tail) for h in hits]).T
    lead = int(hits.argmax())
    prob = (size - 4*depth)/(size - depth)
    corrected = int(hits.sum())
    # For a rival denominator the numerator is smallest at the lead's lower
    # endpoint. Against the lead the one-variable fractional ratio is monotone.
    ratios = [1.]
    for i in range(4):
        for endpoint in (lower[i], upper[i]):
            denominator = hits[i] + endpoint
            if denominator:
                remaining = endpoint if i == lead else lower[lead]
                ratios.append((corrected + prob*remaining)/denominator)
    ratio = float(min(ratios))
    inc = np.zeros(4)
    inc[lead] = prob
    assert abs(ratio - certified(inc, hits, lower, upper)) < 1e-12
    return dict(depth=depth, pilot_hits=hits.tolist(), lead=lead, probability=prob,
                interval=np.stack([lower, upper], axis=1).tolist(), certificate=ratio)


def evaluate(rows, decision):
    depth, lead = decision["depth"], decision["lead"]
    hidden = rows[:, depth:]
    hits = (hidden > ERR_TOL).sum(axis=1)
    paid = sum(decision["pilot_hits"])
    count = rows.shape[1] - 4*depth
    probability = decision["probability"]
    expected = paid + probability*hits[lead]
    interval = np.asarray(decision["interval"])
    return dict(**decision, pilots=4*depth, remaining_purchases=count, remaining_hits=hits.tolist(),
                all_intervals_cover=bool(np.all((interval[:,0] <= hits) & (hits <= interval[:,1]))),
                expected_corrections=float(expected),
                realized_corrections=int(paid + (hidden[lead,:count]>ERR_TOL).sum()),
                expected_residual_excess_mse=float((hidden.sum()-probability*hidden[lead].sum())/rows.size),
                realized_residual_excess_mse=float((hidden.sum()-hidden[lead,:count].sum())/rows.size))


def run():
    year = 2013
    records = json.loads(SOURCE.read_text())
    assert [r["key"] for r in records] == [[region, station,year] for region,station,y in keys() if y==2011]
    metadata, confidence, losses = archive_windows(records, year)
    size = len(confidence)//4
    final = int(np.ceil(.05*size))
    order = np.argsort(confidence[:4*size], kind="stable").reshape(4,size)
    rng = np.random.default_rng(120912+year)
    rows = losses[np.stack([rng.permutation(group) for group in order])]
    depths = [final]
    depth = 8
    while depth < final:
        depths.append(depth)
        depth *= 2
    path = []
    tail = .05/(2*2*4)
    for depth in sorted(depths):
        hits = (rows[:,:depth] > ERR_TOL).sum(axis=1)
        path.append(audit(hits, size, depth, tail/len(depths)))
        if path[-1]["certificate"] >= .95:
            break
    sequential = evaluate(rows, path[-1])
    fixed = evaluate(rows, audit((rows[:,:final] > ERR_TOL).sum(axis=1), size, final, tail))
    totals = (rows>ERR_TOL).sum(axis=1)
    direct = int(totals[0])
    result = dict(year=year, sources=metadata, windows=4*size, excluded_tail=len(losses)-4*size,
                  stratum_size=size, target_frames_requested=18*size, full_target_frames=24*size,
                  scheduled_depths=sorted(depths), sequential_path=path, sequential=sequential, fixed=fixed,
                  unpiloted_margin_corrections=direct, unpiloted_margin_residual_excess_mse=float(rows[1:].sum()/rows.size),
                  unpiloted_best_stratum=int(totals.max()), unpiloted_uniform_expected=float(totals.sum()/4),
                  individual_oracle=int(min(totals.sum(), size)),
                  improves_on_direct=bool(sequential["expected_corrections"]>direct),
                  confirmation_gate=bool(4*size>=1000 and sequential["certificate"]>=.95
                                         and sequential["certificate"]>=fixed["certificate"]+.05
                                         and sequential["expected_corrections"]>=.95*direct))
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stats","run"))
    if parser.parse_args().action == "run":
        run()
    result = json.loads(RESULT.read_text())
    print({k:v for k,v in result.items() if k not in ("sources","sequential_path")})
